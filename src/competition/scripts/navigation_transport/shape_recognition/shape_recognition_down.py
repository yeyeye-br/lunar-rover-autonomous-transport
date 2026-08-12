#!/usr/bin/python3
# coding=utf8

# 通过深度图识别物体的外形进行分类
# 机械臂向下识别
# 可以识别长方体，球，圆柱体

from sklearn.linear_model import LinearRegression  # 保留：用于深度平面补偿/标定
import cv2
import os
import math
import time
import queue
import rospy
import threading
import numpy as np
import sdk.common as common
import message_filters
import transforms3d as tfs
from sensor_msgs.msg import Image as RosImage
from sensor_msgs.msg import CameraInfo
from std_srvs.srv import SetBool, Trigger, TriggerResponse
from servo_msgs.msg import MultiRawIdPosDur
from interfaces.srv import GetRobotPose
from servo_controllers.bus_servo_control import set_servos
from kinematics import kinematics_control


def xyz_quat_to_mat(xyz, quat):
    mat = tfs.quaternions.quat2mat(np.asarray(quat))
    mat = tfs.affines.compose(np.squeeze(np.asarray(xyz)), mat, [1, 1, 1])
    return mat


def xyz_euler_to_mat(xyz, euler, degrees=True):
    if degrees:
        mat = tfs.euler.euler2mat(
            math.radians(euler[0]),
            math.radians(euler[1]),
            math.radians(euler[2])
        )
    else:
        mat = tfs.euler.euler2mat(euler[0], euler[1], euler[2])
    mat = tfs.affines.compose(np.squeeze(np.asarray(xyz)), mat, [1, 1, 1])
    return mat


def mat_to_xyz_euler(mat, degrees=True):
    t, r, _, _ = tfs.affines.decompose(mat)
    if degrees:
        euler = np.degrees(tfs.euler.mat2euler(r))
    else:
        euler = tfs.euler.mat2euler(r)
    return t, euler


def depth_pixel_to_camera(pixel_coords, depth, intrinsics):
    fx, fy, cx, cy = intrinsics
    px, py = pixel_coords
    x = (px - cx) * depth / fx
    y = (py - cy) * depth / fy
    z = depth
    return np.array([x, y, z])


class RgbDepthImageNode:
    # 识别阈值：沿用原代码经验值，集中管理，方便后续微调
    AREA_MIN = 4000
    AREA_MAX = 15000
    # 取物体上表面的深度窗口。不要太小，否则同一个物体每帧轮廓会变；不要太大，否则容易吃到桌面。
    DEPTH_WINDOW_MM = 22
    CURVED_X_STD_THRESHOLD = 1.2
    LARGE_SIDE_THRESHOLD = 120
    SQUARE_PIXEL_TOLERANCE = 12
    CUBE_SIDE_THRESHOLD = 100
    # 方块类轮廓保护参数：用于避免正方体斜放时被深度起伏误判成圆柱
    BOX_LIKE_AREA_RATIO_MIN = 0.70
    BOX_LIKE_ASPECT_MAX = 1.50
    # 调试开关：需要看分类依据时改成 True，正常运行建议保持 False
    CLASSIFY_DEBUG = False
    MASK_VALUE = 1000
    LEFT_MASK_WIDTH = 50
    RIGHT_MASK_START = 590
    RIGHT_MASK_END = 640
    BOTTOM_MASK_START = 320
    BOTTOM_MASK_END = 400
    # 为了提升夹取稳定性：连续多帧锁定同一目标才夹取，并过滤中心/深度跳变。
    STABLE_REQUIRED_FRAMES = 2
    MAX_STABLE_CENTER_JUMP_PX = 22
    MAX_STABLE_DEPTH_JUMP_MM = 12
    TARGET_LOCK_RADIUS_PX = 45
    CENTER_PATCH_RADIUS = 8
    PICK_DEPTH_PERCENTILE = 50
    ANGLE_ASPECT_MIN = 1.35
    READY_POSE = ((1, 500), (2, 500), (3, 150), (4, 130), (5, 500), (10, 200))

    def __init__(self):
        rospy.init_node('shape_recognition', anonymous=True)

        self.last_shape = 'None'
        self.rgb_sub = None
        self.depth_sub = None
        self.info_sub = None
        self.sync = None
        self.endpoint_thread = None

        self.moving = False
        self.count = 0
        self.close = False
        self.endpoint = None
        self.shape = 'None'
        self.calibration_flat = False
        self.calibration_dist = False
        self.pick_state = False
        self.pick_start_time = 0.0
        self.last_sync_time = 0.0

        offset = rospy.get_param('/offset')
        self.shape_dist = rospy.get_param('/shape_dist')
        self.stable_required_frames = int(rospy.get_param('/pick_stable_required_frames', 1))
        self.max_stable_center_jump_px = float(rospy.get_param('/pick_max_stable_center_jump_px', 35.0))
        self.max_stable_depth_jump_mm = float(rospy.get_param('/pick_max_stable_depth_jump_mm', 25.0))
        self.pick_sync_queue_size = int(rospy.get_param('/pick_sync_queue_size', 5))
        self.pick_sync_slop = float(rospy.get_param('/pick_sync_slop', 0.12))
        self.box_grasp_angle_enabled = rospy.get_param('/box_grasp_angle_enabled', True)
        self.box_grasp_angle_gain = float(rospy.get_param('/box_grasp_angle_gain', 1.65))
        self.box_grasp_angle_offset = float(rospy.get_param('/box_grasp_angle_offset', 0.0))
        self.box_grasp_angle_deadband = float(rospy.get_param('/box_grasp_angle_deadband', 5.0))
        self.box_grasp_angle_max = float(rospy.get_param('/box_grasp_angle_max', 85.0))
        self.box_grasp_angle_stable_frames = int(rospy.get_param('/box_grasp_angle_stable_frames', 2))
        self.box_grasp_angle_stable_jump = float(rospy.get_param('/box_grasp_angle_stable_jump', 18.0))
        self.offset_x = offset[0]
        self.offset_y = offset[1]
        self.offset_z = offset[2]

        self.target_shape = self._read_target_shape(default='box')
        rospy.set_param('~target_shape', self.target_shape)
        rospy.set_param('/shape_recognition/arm_retracting', False)
        if not rospy.has_param('/shape_recognition/target_shape'):
            rospy.set_param('/shape_recognition/target_shape', self.target_shape)
        rospy.set_param('~status', 'start')

        self.queue = queue.Queue(maxsize=1)
        self.kernel_3x3 = np.ones((3, 3), np.uint8)
        self.stable_observations = []

        self.config_path = os.path.join(
            os.path.abspath(os.path.join(os.path.split(os.path.realpath(__file__))[0], '../../..')),
            'config/config.yaml'
        )

        self.hand2cam_tf_matrix = np.array([
            [0.0, 0.0, 1.0, -0.105],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.044],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        self.servos_pub = rospy.Publisher(
            '/servo_controllers/port_id_1/multi_id_pos_dur',
            MultiRawIdPosDur,
            queue_size=1
        )
        rospy.sleep(1)

        rospy.Service('~pick', Trigger, self.pick_callback)
        rospy.Service('~calibration_flat', Trigger, self.calibration_flat_callback)
        rospy.Service('~calibration_dist', Trigger, self.calibration_dist_callback)
        rospy.Service('~stop', Trigger, self.stop_callback)
        rospy.Service('~start', Trigger, self.start_callback)
        # 保持原服务名 ~colse，不新增 ~close，避免破坏外部调用兼容性
        rospy.Service('~colse', Trigger, self.close_callback)
        rospy.Timer(rospy.Duration(1.0), self._sync_watchdog_callback)

        rospy.sleep(1)
        rospy.wait_for_service('/gemini_camera/set_ldp')
        rospy.ServiceProxy('/gemini_camera/set_ldp', SetBool)(False)

        self.line_compensation = LinearRegression()
        self.line_depth_compensation = None
        self._rebuild_depth_compensation(rospy.get_param('/shape_flat'))

    # -----------------------------
    # ROS 服务回调
    # -----------------------------
    def start_callback(self, msg):
        self._ensure_endpoint_thread()

        # 防止重复 start 生成多组订阅器和多个同步回调
        if self.rgb_sub is not None or self.depth_sub is not None or self.info_sub is not None:
            return TriggerResponse(success=True)

        self.rgb_sub = message_filters.Subscriber('/gemini_camera/rgb/image_raw', RosImage, queue_size=1)
        self.depth_sub = message_filters.Subscriber('/gemini_camera/depth/image_raw', RosImage, queue_size=1)
        self.info_sub = message_filters.Subscriber('/gemini_camera/depth/camera_info', CameraInfo, queue_size=1)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub, self.info_sub],
            self.pick_sync_queue_size,
            self.pick_sync_slop
        )
        self.sync.registerCallback(self.multi_callback)
        rospy.set_param('~status', 'start')
        return TriggerResponse(success=True)

    def stop_callback(self, msg):
        self.pick_state = False
        self.calibration_flat = False
        self.calibration_dist = False
        self._unregister_subscribers()
        rospy.set_param('~status', 'stop')
        return TriggerResponse(success=True)

    def close_callback(self, msg):
        self.close = True
        return TriggerResponse(success=True)

    def pick_callback(self, msg):
        self._prepare_ready_state(duration=1.5)
        self.pick_state = True
        self.pick_start_time = time.time()
        self.calibration_flat = False
        self.calibration_dist = False
        self.count = 0
        self.last_shape = 'None'
        self.stable_observations = []
        rospy.set_param('~pick', True)
        return TriggerResponse(success=True)

    def calibration_dist_callback(self, msg):
        self._prepare_ready_state(duration=1.2)
        self.pick_state = False
        self.calibration_flat = False
        self.calibration_dist = True
        rospy.set_param('~calibration', True)
        return TriggerResponse(success=True)

    def calibration_flat_callback(self, msg):
        self._prepare_ready_state(duration=1.0)
        self.pick_state = False
        self.calibration_flat = True
        self.calibration_dist = False
        rospy.set_param('~calibration', True)
        return TriggerResponse(success=True)

    def _read_target_shape(self, default='box'):
        # 兼容原代码使用的绝对参数名，同时保留私有参数兜底。
        return rospy.get_param('/shape_recognition/target_shape', rospy.get_param('~target_shape', default))

    def _prepare_ready_state(self, duration):
        self.target_shape = self._read_target_shape(default='box')
        set_servos(self.servos_pub, duration, self.READY_POSE)
        rospy.sleep(duration)

    # -----------------------------
    # 订阅器和末端位姿
    # -----------------------------
    def _ensure_endpoint_thread(self):
        if self.endpoint_thread is None or not self.endpoint_thread.is_alive():
            self.endpoint_thread = threading.Thread(target=self.goto_default)
            self.endpoint_thread.daemon = True
            self.endpoint_thread.start()

    def _unregister_subscribers(self):
        for attr in ('rgb_sub', 'depth_sub', 'info_sub'):
            sub = getattr(self, attr)
            if sub is not None:
                try:
                    sub.unregister()
                except Exception as e:
                    rospy.logwarn('unregister %s error: %s' % (attr, str(e)))
                setattr(self, attr, None)
        self.sync = None

    def goto_default(self):
        pose_srv = rospy.ServiceProxy('/kinematics/get_current_pose', GetRobotPose)
        rate = rospy.Rate(20)
        while not rospy.is_shutdown() and not self.close:
            try:
                endpoint = pose_srv()
                pose_t = endpoint.pose.position
                pose_r = endpoint.pose.orientation
                self.endpoint = xyz_quat_to_mat(
                    [pose_t.x, pose_t.y, pose_t.z],
                    [pose_r.w, pose_r.x, pose_r.y, pose_r.z]
                )
            except Exception as e:
                rospy.logwarn_throttle(5, 'get_current_pose error: %s' % str(e))
            rate.sleep()

    # -----------------------------
    # 夹取动作
    # -----------------------------
    def move(self, shape, pose_t, angle):
        pose_t = np.array(pose_t, dtype=float, copy=True)
        released_status = False
        rospy.set_param('/shape_recognition/arm_retracting', False)

        pose_t[2] += 0.02
        ret1 = kinematics_control.set_pose_target(pose_t, 85)
        if len(ret1[1]) > 0:
            set_servos(
                self.servos_pub,
                0.8,
                ((1, ret1[1][0]), (2, ret1[1][1]), (3, ret1[1][2]), (4, ret1[1][3]), (5, ret1[1][4]))
            )
            rospy.sleep(0.8)

        pose_t[2] -= 0.05
        ret2 = kinematics_control.set_pose_target(pose_t, 85)
        grasp_angle = angle
        if grasp_angle != 0 and len(ret2[1]) > 0:
            grasp_angle = grasp_angle % 180
            grasp_angle = grasp_angle - 180 if grasp_angle > 90 else (grasp_angle + 180 if grasp_angle < -90 else grasp_angle)
            servo_angle = 500 + int(1000 * (grasp_angle + ret2[3][-1]) / 240)
        else:
            servo_angle = 500
        rospy.loginfo('pick grasp angle: shape=%s angle=%.1f servo5=%d', shape, grasp_angle, servo_angle)

        if len(ret2[1]) > 0:
            set_servos(self.servos_pub, 0.8, ((5, servo_angle),))
            rospy.sleep(0.8)
            set_servos(
                self.servos_pub,
                1.0,
                ((1, ret2[1][0]), (2, ret2[1][1]), (3, ret2[1][2]), (4, ret2[1][3]), (5, servo_angle))
            )
            rospy.sleep(1.0)
            set_servos(self.servos_pub, 1.0, ((10, 750),))
            rospy.sleep(1.0)
            rospy.set_param('/shape_recognition/arm_retracting', True)
            rospy.set_param('~status', 'stop')
            released_status = True

        if len(ret1[1]) > 0:
            set_servos(
                self.servos_pub,
                0.8,
                ((1, ret1[1][0]), (2, ret1[1][1]), (3, ret1[1][2]), (4, ret1[1][3]), (5, servo_angle))
            )
            rospy.sleep(0.8)

        set_servos(self.servos_pub, 1.1, ((1, 500), (2, 720), (3, 100), (4, 150), (5, 500), (10, 650)))
        rospy.sleep(1.1)

        rospy.set_param('/shape_recognition/arm_retracting', False)
        if not released_status:
            rospy.set_param('~status', 'stop')
        self.pick_state = False
        self.moving = False
        self.shape = 'None'

    # -----------------------------
    # 图像回调和处理入口
    # -----------------------------
    def multi_callback(self, ros_rgb_image, ros_depth_image, depth_camera_info):
        self.last_sync_time = time.time()
        if self.queue.empty():
            self.queue.put_nowait((ros_rgb_image, ros_depth_image, depth_camera_info))
            self.image_proc()
        elif self.pick_state and not self.moving:
            self._log_pick_reject('sync queue busy, drop frame')

        if self.close:
            rospy.signal_shutdown('shutdown')

    def image_proc(self):
        try:
            ros_rgb_image, ros_depth_image, depth_camera_info = self.queue.get(block=True)

            if self.pick_state and not self.moving:
                self._process_pick_frame(ros_depth_image, depth_camera_info)
            elif self.calibration_flat:
                self._process_calibration_flat(ros_depth_image)
            elif self.calibration_dist:
                self._process_calibration_dist(ros_depth_image)
        except Exception as e:
            rospy.logerr('callback error: %s' % str(e))

    def _sync_watchdog_callback(self, event):
        if not self.pick_state or self.moving:
            return
        now = time.time()
        latest_sync = max(self.last_sync_time, 0.0)
        if now - self.pick_start_time > 1.0 and latest_sync < self.pick_start_time:
            self._log_pick_reject('no synchronized rgb/depth/camera_info')
        elif latest_sync > 0.0 and now - latest_sync > 1.0:
            self._log_pick_reject('synchronized frame timeout')

    # -----------------------------
    # 深度图通用工具
    # -----------------------------
    def _depth_msg_to_array(self, ros_depth_image):
        return np.ndarray(
            shape=(ros_depth_image.height, ros_depth_image.width),
            dtype=np.uint16,
            buffer=ros_depth_image.data
        )

    def _rebuild_depth_compensation(self, shape_flat):
        self.line_compensation.fit(
            [[20], [200], [350]],
            [[float(shape_flat[0])], [1.0], [float(shape_flat[1])]]
        )
        rows = np.arange(400, dtype=np.float32).reshape(-1, 1)
        self.line_depth_compensation = self.line_compensation.predict(rows).astype(np.float32).reshape(-1)

    def _get_depth_compensation(self, height):
        if self.line_depth_compensation is not None and len(self.line_depth_compensation) == height:
            return self.line_depth_compensation
        rows = np.arange(height, dtype=np.float32).reshape(-1, 1)
        return self.line_compensation.predict(rows).astype(np.float32).reshape(-1)

    def _prepare_depth_image(self, raw_depth_image):
        depth_image = raw_depth_image.astype(np.float32, copy=True)
        h, w = depth_image.shape[:2]

        compensation = self._get_depth_compensation(h)
        depth_image *= compensation[:, None]

        # 屏蔽固定区域：使用标量赋值，避免每帧构造大数组
        depth_image[:, :min(self.LEFT_MASK_WIDTH, w)] = self.MASK_VALUE
        if w > self.RIGHT_MASK_START:
            depth_image[:, self.RIGHT_MASK_START:min(self.RIGHT_MASK_END, w)] = self.MASK_VALUE
        if h > self.BOTTOM_MASK_START:
            depth_image[self.BOTTOM_MASK_START:min(self.BOTTOM_MASK_END, h), :] = self.MASK_VALUE
        return depth_image

    def _find_nearest_depth(self, depth_image):
        h, w = depth_image.shape[:2]
        flat = depth_image.reshape(-1)

        # 不直接拿全图最小值。单个深度噪点会让 mask 只围住噪点，导致中心一会儿准一会儿偏。
        # 这里先只看比标定距离更近的像素，再取低百分位作为“稳定最近深度”。
        object_limit = float(self.shape_dist) - 2.0
        valid_mask = (flat > 0) & (flat < object_limit)
        valid_indexes = np.flatnonzero(valid_mask)
        if valid_indexes.size < 30:
            return None

        valid_depths = flat[valid_indexes]
        front_depth = float(np.percentile(valid_depths, 3))
        nearest_flat_index = valid_indexes[int(np.argmin(np.abs(valid_depths - front_depth)))]
        min_y = int(nearest_flat_index // w)
        min_x = int(nearest_flat_index - min_y * w)
        return min_x, min_y, front_depth

    def _build_near_mask(self, depth_image, min_dist):
        # 上限同时受 shape_dist 限制，避免深度窗口稍大时把桌面也连进来。
        object_limit = float(self.shape_dist) - 2.0
        upper = min(float(min_dist) + self.DEPTH_WINDOW_MM, object_limit)
        near_mask = ((depth_image > 0) & (depth_image <= upper) & (depth_image < object_limit)).astype(np.uint8) * 255
        near_mask = cv2.morphologyEx(near_mask, cv2.MORPH_OPEN, self.kernel_3x3)
        near_mask = cv2.morphologyEx(near_mask, cv2.MORPH_CLOSE, self.kernel_3x3)
        return near_mask

    # -----------------------------
    # 传统轮廓识别
    # -----------------------------
    def _log_pick_reject(self, reason, target_shape=None, current_shape=None, min_dist=None,
                         area=None, cx=None, cy=None, depth=None):
        if target_shape is None:
            target_shape = self.target_shape
        rospy.logwarn_throttle(
            1.0,
            'pick reject: reason=%s target_shape=%s current_shape=%s min_dist=%s area=%s cx=%s cy=%s depth=%s count=%s' %
            (reason, target_shape, current_shape, min_dist, area, cx, cy, depth, self.count)
        )

    def _process_pick_frame(self, ros_depth_image, depth_camera_info):
        raw_depth_image = self._depth_msg_to_array(ros_depth_image)
        depth_image = self._prepare_depth_image(raw_depth_image)

        nearest = self._find_nearest_depth(depth_image)
        if nearest is None:
            self._log_pick_reject('no valid near depth')
            self._reset_detection_state()
            return

        min_x, min_y, min_dist = nearest
        if min_dist > self.shape_dist - 2:
            self._log_pick_reject('nearest depth too far', min_dist=min_dist)
            self._reset_detection_state()
            return

        depth_bit = self._build_near_mask(depth_image, min_dist)
        contours_data = cv2.findContours(depth_bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_data[-2]

        target_shape = self._read_target_shape(default='box')
        self.target_shape = target_shape
        if not contours:
            self._log_pick_reject('no contour', target_shape=target_shape, min_dist=min_dist)

        # 第二版速度快，但直接用“全图最近深度 + 当前轮廓中心”容易出现中心和深度不属于同一目标。
        # 这里先收集所有目标候选，再在目标轮廓内部取稳健深度，夹取坐标会更可靠。
        candidates = []
        mismatch_shape = None
        rejected_area = None
        for contour in contours:
            if self.moving:
                return

            area = cv2.contourArea(contour)
            result = self._classify_contour(depth_image, contour)
            if result is None:
                rejected_area = area
                continue

            current_shape, angle = result
            if current_shape != target_shape:
                mismatch_shape = current_shape
                continue

            center = self._contour_center(contour, depth_image, current_shape)
            if center is None:
                self._log_pick_reject(
                    'no contour center',
                    target_shape=target_shape,
                    current_shape=current_shape,
                    min_dist=min_dist,
                    area=area
                )
                continue

            pick_depth = self._robust_contour_depth(depth_image, contour, min_dist, center)
            if pick_depth is None:
                self._log_pick_reject(
                    'no contour depth',
                    target_shape=target_shape,
                    current_shape=current_shape,
                    min_dist=min_dist,
                    area=area,
                    cx=center[0],
                    cy=center[1]
                )
                continue

            candidates.append({
                'shape': current_shape,
                'contour': contour,
                'center': center,
                'depth': pick_depth,
                'angle': angle,
                'area': cv2.contourArea(contour)
            })

        if not candidates:
            if mismatch_shape is not None:
                self._log_pick_reject(
                    'shape mismatch',
                    target_shape=target_shape,
                    current_shape=mismatch_shape,
                    min_dist=min_dist,
                    area=rejected_area
                )
            elif rejected_area is not None:
                self._log_pick_reject(
                    'contour classify rejected',
                    target_shape=target_shape,
                    min_dist=min_dist,
                    area=rejected_area
                )
            else:
                self._log_pick_reject('no target candidate', target_shape=target_shape, min_dist=min_dist)
            self._reset_detection_state()
            return

        # 若同形状出现多个候选，优先锁定上一帧附近的目标；第一次识别则选面积最大的完整轮廓。
        candidate = self._select_candidate(candidates)
        if candidate is None:
            self._log_pick_reject('no selected candidate', target_shape=target_shape, min_dist=min_dist)
            self._reset_detection_state()
            return

        detected_shape = candidate['shape']
        cx, cy = candidate['center']
        pick_depth = candidate['depth']
        selected_angle = candidate['angle']

        self.shape = detected_shape
        if not self._is_stable_target(detected_shape, cx, cy, pick_depth, selected_angle):
            return

        if self.endpoint is None:
            self._log_pick_reject(
                'endpoint is not ready',
                target_shape=target_shape,
                current_shape=detected_shape,
                min_dist=min_dist,
                area=candidate['area'],
                cx=cx,
                cy=cy,
                depth=pick_depth
            )
            return

        cx, cy, pick_depth, selected_angle = self._get_stable_pick_observation()
        k = depth_camera_info.K
        position = depth_pixel_to_camera((cx, cy), pick_depth / 1000.0, (k[0], k[4], k[2], k[5]))
        # 保留第一版夹取补偿，不改外部标定参数和服务/话题。
        position[0] -= 0.0171

        pose_end = np.matmul(self.hand2cam_tf_matrix, xyz_euler_to_mat(position, (0, 0, 0)))
        world_pose = np.matmul(self.endpoint, pose_end)
        pose_t, pose_r = mat_to_xyz_euler(world_pose)

        pose_t[0] += self.offset_x
        pose_t[1] += self.offset_y
        pose_t[2] += self.offset_z

        self.count = 0
        self.stable_observations = []
        self.pick_state = False
        self.moving = True
        move_thread = threading.Thread(target=self.move, args=(detected_shape, pose_t, selected_angle))
        move_thread.daemon = True
        move_thread.start()

    def _contour_center(self, contour, depth_image=None, shape='None'):
        # 夹取中心不能只靠 moments：深度 mask 每帧边缘会有细小变化，moments 会被边缘噪声带偏。
        # 方块/长方体优先用旋转矩形中心，圆柱优先用外接圆中心，再结合有效深度像素的中位数中心做保护。
        rect = cv2.minAreaRect(contour)
        rect_center = rect[0]
        (circle_x, circle_y), _ = cv2.minEnclosingCircle(contour)

        if shape == 'cylinder':
            base_center = (float(circle_x), float(circle_y))
        else:
            base_center = (float(rect_center[0]), float(rect_center[1]))

        if depth_image is None:
            return base_center

        mask = np.zeros(depth_image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        ys, xs = np.where((mask > 0) & (depth_image > 0) & (depth_image < float(self.shape_dist) - 2.0))
        if xs.size < 20:
            return base_center

        pixel_center = (float(np.median(xs)), float(np.median(ys)))
        distance = math.hypot(pixel_center[0] - base_center[0], pixel_center[1] - base_center[1])

        # 两种中心差得不多时取平均，差很多时相信几何中心，避免被局部深度空洞拉偏。
        if distance <= 18:
            return ((base_center[0] + pixel_center[0]) / 2.0, (base_center[1] + pixel_center[1]) / 2.0)
        return base_center

    def _robust_contour_depth(self, depth_image, contour, min_dist, center=None):
        # 在“当前目标轮廓内部”取深度，避免使用到别的物体或边缘噪声的最近点。
        # 用中心小窗口的中位数作为夹取深度，比取最小值/10%分位更不容易把坐标投影到物体前缘。
        object_limit = float(self.shape_dist) - 2.0
        mask = np.zeros(depth_image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)

        if center is not None:
            cx, cy = int(round(center[0])), int(round(center[1]))
            r = self.CENTER_PATCH_RADIUS
            y0 = max(0, cy - r)
            y1 = min(depth_image.shape[0], cy + r + 1)
            x0 = max(0, cx - r)
            x1 = min(depth_image.shape[1], cx + r + 1)
            patch_depth = depth_image[y0:y1, x0:x1]
            patch_mask = mask[y0:y1, x0:x1]
            patch_valid = patch_depth[(patch_mask > 0) & (patch_depth > 0) & (patch_depth < object_limit)]
            if patch_valid.size >= 8:
                return float(np.median(patch_valid))

        valid = depth_image[(mask > 0) & (depth_image > 0) & (depth_image < object_limit)]
        if valid.size < 20:
            # 兜底：如果轮廓过窄或深度空洞较多，就回到当前 near-mask 范围。
            valid = depth_image[(mask > 0) & (depth_image > 0) & (depth_image <= min_dist + self.DEPTH_WINDOW_MM)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, self.PICK_DEPTH_PERCENTILE))

    def _select_candidate(self, candidates):
        if not candidates:
            return None

        # 已经连续识别到目标后，优先选择离上一次中心最近的候选，避免在多个轮廓/噪声之间跳。
        if self.stable_observations:
            last = self.stable_observations[-1]
            locked = []
            for item in candidates:
                cx, cy = item['center']
                distance = math.hypot(cx - last['cx'], cy - last['cy'])
                if distance <= self.TARGET_LOCK_RADIUS_PX:
                    item = dict(item)
                    item['lock_distance'] = distance
                    locked.append(item)
            if locked:
                return min(locked, key=lambda item: (item['lock_distance'], -item['area']))

        # 第一次没有锁定对象时，选面积最大的完整轮廓，不选单个最近深度点。
        return max(candidates, key=lambda item: item['area'])

    def _classify_contour(self, depth_image, contour):
        area = cv2.contourArea(contour)
        if area < self.AREA_MIN or area > self.AREA_MAX:
            self._log_pick_reject('contour area out of range', area=area)
            return None

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            self._log_pick_reject('invalid contour perimeter', area=area)
            return None

        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        x, y, w, h = cv2.boundingRect(approx)
        if w <= 0 or h <= 0:
            self._log_pick_reject('invalid contour bounds', area=area)
            return None

        # 取轮廓中间几行的深度变化，保留原来的圆柱深度判据。
        # 注意：这个判据对斜放正方体也可能敏感，所以不能放在方块判断之前。
        y_mid = y + h // 2
        row_start = max(0, y_mid - 2)
        row_end = min(depth_image.shape[0], y_mid + 2)
        x_contour_depth = depth_image[row_start:row_end, x:x + w]
        if x_contour_depth.size == 0:
            return None

        x_depth = np.where(x_contour_depth == 0, np.nan, x_contour_depth)
        x_depth_std = np.nanstd(x_depth)
        if np.isnan(x_depth_std):
            self._log_pick_reject('invalid contour depth std', area=area)
            return None

        max_side = max(w, h)

        # 关键修正：先用旋转矩形判断“方块类轮廓”，再允许判圆柱。
        # 正方体斜着摆放时，普通 boundingRect 会变宽变高，但 minAreaRect 仍能贴住真实外轮廓。
        rect = cv2.minAreaRect(contour)
        (_, _), (rect_w, rect_h), _ = rect
        is_box_like = False
        area_ratio = 0.0
        aspect = 999.0
        if rect_w > 0 and rect_h > 0:
            rect_area = rect_w * rect_h
            area_ratio = area / rect_area if rect_area > 0 else 0.0
            aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
            is_box_like = (
                area_ratio >= self.BOX_LIKE_AREA_RATIO_MIN and
                aspect <= self.BOX_LIKE_ASPECT_MAX
            )

        if self.CLASSIFY_DEBUG:
            rospy.loginfo_throttle(
                1,
                'shape classify: area=%.1f w=%d h=%d x_std=%.2f area_ratio=%.2f aspect=%.2f box_like=%s' %
                (area, w, h, x_depth_std, area_ratio, aspect, str(is_box_like))
            )

        if is_box_like:
            # 保留原逻辑的 cube/box 输出规则：近似正方形且较大为 cube，近似正方形且较小为 box。
            # 这里仍使用 max_side，是为了不改变原有 cube/box 大小分界习惯。
            shape = 'cube' if max_side > self.CUBE_SIDE_THRESHOLD else 'box'
            angle = self._calc_grasp_angle(contour, shape)
            return shape, angle

        # 只有不像方块类轮廓时，才允许用深度起伏判圆柱。
        if x_depth_std > self.CURVED_X_STD_THRESHOLD and max_side <= self.LARGE_SIDE_THRESHOLD:
            return 'cylinder', 0

        # 兜底：非圆柱按 cube 处理，保持原代码“非正方形按 cube”的抓取逻辑。
        angle = self._calc_grasp_angle(contour, 'cube')
        return 'cube', angle

    def _calc_grasp_angle(self, contour, shape):
        center, (width, height), angle = cv2.minAreaRect(contour)
        if width <= 0 or height <= 0:
            return 0

        aspect = max(width, height) / min(width, height)
        if shape == 'cylinder':
            return 0
        if shape == 'cube' and aspect < self.ANGLE_ASPECT_MIN:
            return 0
        if shape == 'box' and not self.box_grasp_angle_enabled:
            return 0

        if angle < -45:
            angle += 90
        if width > height:
            angle += 90
        angle = angle % 180
        angle = angle - 180 if angle > 90 else angle

        if shape == 'box':
            if abs(angle) < self.box_grasp_angle_deadband:
                return 0
            angle = angle * self.box_grasp_angle_gain + self.box_grasp_angle_offset
            angle = angle % 180
            angle = angle - 180 if angle > 90 else angle
            max_angle = abs(self.box_grasp_angle_max)
            angle = max(-max_angle, min(max_angle, angle))
        return angle

    def _angle_diff(self, angle_a, angle_b):
        return abs((float(angle_a) - float(angle_b) + 90.0) % 180.0 - 90.0)

    def _is_stable_target(self, detected_shape, cx, cy, pick_depth, angle):
        if detected_shape != self.target_shape:
            self._log_pick_reject(
                'stable shape mismatch',
                current_shape=detected_shape,
                cx=cx,
                cy=cy,
                depth=pick_depth
            )
            self._reset_detection_state(keep_last_shape=detected_shape)
            return False

        observation = {
            'cx': float(cx),
            'cy': float(cy),
            'depth': float(pick_depth),
            'angle': float(angle)
        }

        if self.last_shape == detected_shape and self.stable_observations:
            last = self.stable_observations[-1]
            jump = math.hypot(observation['cx'] - last['cx'], observation['cy'] - last['cy'])
            depth_jump = abs(observation['depth'] - last['depth'])
            stable_motion = jump <= self.max_stable_center_jump_px and depth_jump <= self.max_stable_depth_jump_mm
            stable_angle = True
            if detected_shape == 'box':
                stable_angle = self._angle_diff(observation['angle'], last['angle']) <= self.box_grasp_angle_stable_jump
            if stable_motion and stable_angle:
                self.count += 1
            else:
                # 中心或深度突然跳动，通常是轮廓切到噪声/另一个物体，重新计数。
                self._log_pick_reject(
                    'unstable target jump %.1fpx %.1fmm' % (jump, depth_jump),
                    current_shape=detected_shape,
                    cx=cx,
                    cy=cy,
                    depth=pick_depth
                )
                self.count = 1
                self.stable_observations = []
        else:
            self.count = 1
            self.stable_observations = []

        self.last_shape = detected_shape
        self.stable_observations.append(observation)
        required_frames = self.stable_required_frames
        if detected_shape == 'box':
            required_frames = max(required_frames, self.box_grasp_angle_stable_frames)

        if len(self.stable_observations) > required_frames:
            self.stable_observations = self.stable_observations[-required_frames:]

        if self.count < required_frames:
            self._log_pick_reject(
                'waiting stable frame',
                current_shape=detected_shape,
                cx=cx,
                cy=cy,
                depth=pick_depth
            )
        else:
            rospy.loginfo(
                'pick target stable: shape=%s cx=%.1f cy=%.1f depth=%.1f angle=%.1f',
                detected_shape,
                cx,
                cy,
                pick_depth,
                angle
            )
        return self.count >= required_frames

    def _get_stable_pick_observation(self):
        if not self.stable_observations:
            return 0.0, 0.0, 0.0, 0.0

        cx = float(np.median([item['cx'] for item in self.stable_observations]))
        cy = float(np.median([item['cy'] for item in self.stable_observations]))
        depth = float(np.median([item['depth'] for item in self.stable_observations]))
        angle = float(np.median([item['angle'] for item in self.stable_observations]))
        return cx, cy, depth, angle

    def _reset_detection_state(self, keep_last_shape='None'):
        self.shape = 'None'
        self.last_shape = keep_last_shape
        self.count = 0
        self.stable_observations = []

    # -----------------------------
    # 标定
    # -----------------------------
    def _process_calibration_flat(self, ros_depth_image):
        depth_image = self._depth_msg_to_array(ros_depth_image)

        data_20 = float(np.max(depth_image[20]))
        data_200 = float(np.max(depth_image[200]))
        data_350 = float(np.max(depth_image[350]))

        if data_20 <= 0 or data_350 <= 0:
            rospy.logerr('calibration_flat failed: invalid depth data')
            self._finish_calibration()
            return

        calibration_20 = float(data_200 / data_20)
        calibration_350 = float(data_200 / data_350)

        print('正在保存参数shape_flat')
        config = common.get_yaml_data(self.config_path)
        config['shape_flat'][0] = calibration_20
        config['shape_flat'][1] = calibration_350
        common.save_yaml_data(config, self.config_path)

        self._rebuild_depth_compensation([calibration_20, calibration_350])
        print('保存完毕shape_flat')
        self._finish_calibration()

    def _process_calibration_dist(self, ros_depth_image):
        raw_depth_image = self._depth_msg_to_array(ros_depth_image)
        depth_image = self._prepare_depth_image(raw_depth_image)
        nearest = self._find_nearest_depth(depth_image)

        if nearest is None:
            rospy.logerr('calibration_dist failed: no valid depth')
            self._finish_calibration()
            return

        min_x, min_y, min_dist = nearest
        print('正在保存参数shape_dist')
        config = common.get_yaml_data(self.config_path)
        config['shape_dist'] = float(min_dist)
        common.save_yaml_data(config, self.config_path)
        self.shape_dist = float(min_dist)
        print('保存完毕shape_dist')
        self._finish_calibration()

    def _finish_calibration(self):
        self.calibration_flat = False
        self.calibration_dist = False
        rospy.set_param('~calibration', False)
        self._unregister_subscribers()


if __name__ == '__main__':
    node = RgbDepthImageNode()
    try:
        rospy.spin()
    except Exception as e:
        rospy.logerr(str(e))
