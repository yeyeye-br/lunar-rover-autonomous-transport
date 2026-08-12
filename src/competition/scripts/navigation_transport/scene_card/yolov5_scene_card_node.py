#!/usr/bin/env python3
# encoding: utf-8
import os
import cv2
import rospy
import signal
import threading
import numpy as np
from sdk import common
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger, TriggerResponse
from yolov5_trt_scene_card import YoLov5TRT
import pycuda.driver as drv
import pycuda.autoinit

MODE_PATH = os.path.split(os.path.realpath(__file__))[0]


def _as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


class Yolov5Node:
    def __init__(self, name):
        rospy.init_node(name)
        self.start = False
        self.running = True
        self.yolov5 = None
        self.image_sub = None
        self.model_lock = threading.Lock()
        self.result_image_pub = None
        self._latest_annotated = None
        self._detect_lock = threading.Lock()
        self._decision_lock = threading.Lock()
        self._view_timer = None

        self.engine = rospy.get_param('~engine', 'model/scene_card.engine')
        self.lib = rospy.get_param('~lib', 'model/scene_card_libmyplugins.so')
        self.conf_thresh = rospy.get_param('~conf_thresh', 0.8)
        self.camera_name = rospy.get_param('~camera_name', 'astra_camera')
        self.calibration = _as_bool(rospy.get_param('~calibration', False))
        self.publish_object_image = _as_bool(rospy.get_param('~publish_object_image', False))
        self.auto_start = _as_bool(rospy.get_param('~auto_start', False))
        self.show_annotation = self.calibration or self.publish_object_image
        self.stable_count = max(1, int(rospy.get_param('~stable_count', 2)))
        self.vote_frames = max(1, int(rospy.get_param('~vote_frames', 5)))
        self._reset_detect_state()

        classes_file = rospy.get_param('~classes_file', 'model/classes.names')
        if classes_file:
            if not os.path.isabs(classes_file):
                classes_file = os.path.join(MODE_PATH, classes_file)
            with open(classes_file, 'r', encoding='utf-8') as fp:
                self.classes = [line.strip() for line in fp if line.strip()]
        else:
            self.classes = rospy.get_param('/classes')

        rospy.set_param('~close', False)
        rospy.set_param('~shape', 'None')

        camera_srv = '/%s/set_ldp' % self.camera_name
        try:
            rospy.wait_for_service(camera_srv, timeout=60)
        except rospy.ROSException:
            rospy.logwarn('wait camera service timeout: %s, keep node alive', camera_srv)

        if self.show_annotation:
            self._ensure_image_publisher(force=True)

        rospy.Service('/yolov5_scene_card/start', Trigger, self.start_srv_callback)
        rospy.Service('/yolov5_scene_card/stop', Trigger, self.stop_srv_callback)
        rospy.Service('/yolov5_scene_card/calibration', Trigger, self.calibration_srv_callback)
        rospy.Service('/yolov5_scene_card/preload', Trigger, self.preload_srv_callback)
        rospy.set_param('~init_finish', True)

        signal.signal(signal.SIGINT, self.shutdown)
        if self.auto_start:
            rospy.Timer(rospy.Duration(0.5), self._auto_start_callback, oneshot=True)

    def _auto_start_callback(self, _event):
        self._begin_detect()

    def _load_model(self):
        with self.model_lock:
            if self.yolov5 is not None:
                rospy.loginfo('scene card yolov5 model already loaded')
                return
            rospy.loginfo('load scene card yolov5 model')
            self.yolov5 = YoLov5TRT(
                os.path.join(MODE_PATH, self.engine),
                os.path.join(MODE_PATH, self.lib),
                self.classes,
                self.conf_thresh,
            )
            drv.Context.pop()

    def _release_model(self):
        with self.model_lock:
            if self.yolov5 is None:
                return
            try:
                self.yolov5.destroy()
            except Exception as e:
                rospy.logwarn('destroy scene card yolov5 model failed: %s', e)
            self.yolov5 = None

    def _subscribe_camera(self):
        if self.image_sub is not None:
            return
        topic = '/%s/rgb/image_raw' % self.camera_name
        rospy.loginfo('subscribe camera topic: %s', topic)
        self.image_sub = rospy.Subscriber(topic, Image, self.image_callback, queue_size=1)

    def _unsubscribe_camera(self):
        if self.image_sub is None:
            return
        try:
            self.image_sub.unregister()
        except Exception as e:
            rospy.logwarn('unsubscribe scene card image topic failed: %s', e)
        self.image_sub = None

    def _ensure_image_publisher(self, force=False):
        if self.result_image_pub is None:
            if not force and not self.show_annotation:
                return
            self.result_image_pub = rospy.Publisher('object_image', Image, queue_size=1, latch=True)
            rospy.loginfo('publish detect image: /%s/object_image', rospy.get_name().lstrip('/'))
        if self._view_timer is None:
            self._view_timer = rospy.Timer(rospy.Duration(0.2), self._publish_view)

    def preload_srv_callback(self, msg):
        try:
            self._load_model()
            return TriggerResponse(success=True, message='scene card yolov5 model loaded')
        except Exception as e:
            rospy.logerr('preload scene card yolov5 model failed: %s', e)
            return TriggerResponse(success=False, message=str(e))

    def calibration_srv_callback(self, msg):
        self.calibration = True
        self.show_annotation = True
        self._ensure_image_publisher(force=True)
        return TriggerResponse(success=True)

    def _reset_detect_state(self):
        with self._decision_lock:
            self._last_label = None
            self._stable_seen = 0
            self._valid_frames = 0
            self._vote_counts = {}
            self._vote_scores = {}

    def _update_detect_decision(self, label, score):
        if label is None:
            return None

        with self._decision_lock:
            self._valid_frames += 1
            if label == self._last_label:
                self._stable_seen += 1
            else:
                self._last_label = label
                self._stable_seen = 1

            self._vote_counts[label] = self._vote_counts.get(label, 0) + 1
            self._vote_scores[label] = self._vote_scores.get(label, 0.0) + float(score)
            rospy.loginfo(
                'scene card candidate frame=%d label=%s score=%.3f stable=%d/%d vote=%d/%d',
                self._valid_frames,
                label,
                float(score),
                self._stable_seen,
                self.stable_count,
                self._vote_counts[label],
                self.vote_frames,
            )

            if self._stable_seen >= self.stable_count:
                return label

            if self._valid_frames >= self.vote_frames:
                return max(
                    self._vote_counts,
                    key=lambda item: (self._vote_counts[item], self._vote_scores.get(item, 0.0)),
                )

        return None

    def _begin_detect(self):
        self._reset_detect_state()
        rospy.set_param('~shape', 'None')
        rospy.set_param('~close', False)
        self._latest_annotated = None
        if self.start:
            return
        rospy.loginfo('start scene card yolov5 detect')
        self._load_model()
        self.start = True
        self._subscribe_camera()

    def start_srv_callback(self, msg):
        try:
            self._begin_detect()
            return TriggerResponse(success=True)
        except Exception as e:
            rospy.logerr('start scene card yolov5 detect failed: %s', e)
            return TriggerResponse(success=False, message=str(e))

    def stop_srv_callback(self, msg):
        rospy.loginfo('stop scene card yolov5 detect')
        self.start = False
        rospy.set_param('~close', False)
        self._unsubscribe_camera()
        return TriggerResponse(success=True)

    def _annotate_image(self, image, boxes, scores, classid):
        annotated = image.copy()
        for box, cls_conf, cls_id in zip(boxes, scores, classid):
            cls_id = int(cls_id)
            if not 0 <= cls_id < len(self.classes):
                continue
            color = common.colors(cls_id, True)
            common.plot_one_box(
                box,
                annotated,
                color=color,
                label='{}:{:.2f}'.format(self.classes[cls_id], cls_conf),
            )
        return annotated

    def _get_display_frame(self):
        with self._detect_lock:
            if self._latest_annotated is not None:
                return self._latest_annotated.copy()
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def _publish_view(self, _event):
        if self.result_image_pub is None:
            return
        self.result_image_pub.publish(
            common.cv2_image2ros(self._get_display_frame(), frame_id='yolov5_scene_card')
        )

    def image_callback(self, ros_image):
        if not self.start:
            return
        try:
            rgb_image = np.ndarray(
                shape=(ros_image.height, ros_image.width, 3),
                dtype=np.uint8,
                buffer=ros_image.data,
            )
            image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            detected_label = None
            detected_score = 0.0
            with self.model_lock:
                if self.yolov5 is None:
                    rospy.logwarn('scene card yolov5 model is not loaded')
                    return
                boxes, scores, classid = self.yolov5.infer(image)

            for box, cls_conf, cls_id in zip(boxes, scores, classid):
                cls_id = int(cls_id)
                if not 0 <= cls_id < len(self.classes):
                    continue
                if detected_label is None:
                    detected_label = self.classes[cls_id]
                    detected_score = float(cls_conf)

            if self.show_annotation:
                if boxes:
                    annotated = self._annotate_image(image, boxes, scores, classid)
                else:
                    annotated = image.copy()
                with self._detect_lock:
                    self._latest_annotated = annotated

            final_label = self._update_detect_decision(detected_label, detected_score)
            if final_label is not None:
                rospy.set_param('~shape', final_label)
                self.start = False
                rospy.loginfo('scene card stable result: %s', final_label)
                print('shape', final_label)
        except Exception as e:
            rospy.logerr('scene card yolov5 detect failed: %s', e)

    def shutdown(self, signum, frame):
        self.running = False
        self.start = False
        self._unsubscribe_camera()
        self._release_model()
        rospy.loginfo('shutdown')


if __name__ == '__main__':
    node = Yolov5Node('yolov5_scene_card')
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
