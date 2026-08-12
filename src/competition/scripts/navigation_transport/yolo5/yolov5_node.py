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
from yolov5_trt_6_2 import YoLov5TRT
import pycuda.driver as drv
import pycuda.autoinit

MODE_PATH = os.path.split(os.path.realpath(__file__))[0]


class Yolov5Node:
    def __init__(self, name):
        rospy.init_node(name)
        self.start = False
        self.running = True
        self.yolov5 = None
        self.image_sub = None
        self.model_lock = threading.Lock()
        self.result_image_pub = None

        self.engine = rospy.get_param('~engine')
        self.lib = rospy.get_param('~lib')
        self.conf_thresh = rospy.get_param('~conf_thresh', 0.9)
        self.camera_name = rospy.get_param('~camera_name', 'astra_camera')
        self.calibration = rospy.get_param('~calibration', False)
        self.classes = rospy.get_param('/classes')

        rospy.set_param('~close', False)
        rospy.set_param('~shape', 'None')

        rospy.wait_for_service('/%s/set_ldp' % self.camera_name)
        rospy.Service('/yolov5/start', Trigger, self.start_srv_callback)
        rospy.Service('/yolov5/stop', Trigger, self.stop_srv_callback)
        rospy.Service('/yolov5/calibration', Trigger, self.calibration_srv_callback)
        rospy.Service('/yolov5/preload', Trigger, self.preload_srv_callback)
        rospy.set_param('~init_finish', True)
        signal.signal(signal.SIGINT, self.shutdown)

    def _load_model(self):
        with self.model_lock:
            if self.yolov5 is not None:
                rospy.loginfo('yolov5 model already loaded')
                return
            rospy.loginfo('load yolov5 model')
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
                rospy.logwarn('destroy yolov5 model failed: %s', e)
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
            rospy.logwarn('unsubscribe yolov5 image topic failed: %s', e)
        self.image_sub = None

    def preload_srv_callback(self, msg):
        try:
            self._load_model()
            return TriggerResponse(success=True, message='yolov5 model loaded')
        except Exception as e:
            rospy.logerr('preload yolov5 model failed: %s', e)
            return TriggerResponse(success=False, message=str(e))

    def calibration_srv_callback(self, msg):
        self.calibration = True
        if self.result_image_pub is None:
            self.result_image_pub = rospy.Publisher('~object_image', Image, queue_size=1)
        return TriggerResponse(success=True)

    def start_srv_callback(self, msg):
        rospy.loginfo('start yolov5 detect')
        try:
            self._load_model()
            rospy.set_param('~shape', 'None')
            rospy.set_param('~close', False)
            self.start = True
            self._subscribe_camera()
            return TriggerResponse(success=True)
        except Exception as e:
            rospy.logerr('start yolov5 detect failed: %s', e)
            return TriggerResponse(success=False, message=str(e))

    def stop_srv_callback(self, msg):
        rospy.loginfo('stop yolov5 detect')
        self.start = False
        rospy.set_param('~close', False)
        self._unsubscribe_camera()
        self._release_model()
        return TriggerResponse(success=True)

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
            with self.model_lock:
                if self.yolov5 is None:
                    rospy.logwarn('yolov5 model is not loaded')
                    return
                boxes, scores, classid = self.yolov5.infer(image)

            for box, cls_conf, cls_id in zip(boxes, scores, classid):
                cls_id = int(cls_id)
                if not 0 <= cls_id < len(self.classes):
                    continue
                if detected_label is None:
                    detected_label = self.classes[cls_id]
                if self.calibration and self.result_image_pub is not None:
                    color = common.colors(cls_id, True)
                    common.plot_one_box(
                        box,
                        image,
                        color=color,
                        label='{}:{:.2f}'.format(self.classes[cls_id], cls_conf),
                    )

            if detected_label is not None:
                rospy.set_param('~shape', detected_label)
                print('shape', detected_label)

            if self.calibration and self.result_image_pub is not None:
                self.result_image_pub.publish(common.cv2_image2ros(image, frame_id='yolov5'))
        except Exception as e:
            rospy.logerr('yolov5 detect failed: %s', e)

    def shutdown(self, signum, frame):
        self.running = False
        self.start = False
        self._unsubscribe_camera()
        self._release_model()
        rospy.loginfo('shutdown')


if __name__ == '__main__':
    node = Yolov5Node('yolov5')
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
