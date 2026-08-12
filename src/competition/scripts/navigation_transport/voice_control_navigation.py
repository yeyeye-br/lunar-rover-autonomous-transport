#!/usr/bin/env python3
# encoding: utf-8
# 语音控制导航
import os
import json
import rospy
import signal
import math
import time
import threading
try:
    import queue
except ImportError:
    import Queue as queue
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String, Int32
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from std_srvs.srv import Trigger, TriggerResponse, Empty
from xf_mic_asr_offline import voice_play
from geometry_msgs.msg import Twist, PoseStamped, Pose, PoseWithCovarianceStamped
from move_base_msgs.msg import MoveBaseActionResult
from actionlib_msgs.msg import GoalStatusArray, GoalID
from ros_robot_controller.msg import BuzzerState
from servo_controllers import bus_servo_control
from servo_msgs.msg import MultiRawIdPosDur
#将rpy转换成qua
def rpy2qua(roll, pitch, yaw):
    cy = math.cos(yaw*0.5)
    sy = math.sin(yaw*0.5)
    cp = math.cos(pitch*0.5)
    sp = math.sin(pitch*0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    
    q = Pose()
    q.orientation.w = cy * cp * cr + sy * sp * sr
    q.orientation.x = cy * cp * sr - sy * sp * cr
    q.orientation.y = sy * cp * sr + cy * sp * cr
    q.orientation.z = sy * cp * cr - cy * sp * sr
    return q.orientation

def qua2yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle

class VoiceControlNavNode:
    def __init__(self, name):
        rospy.init_node(name)
        
        self.words = None #语音识别到的内容
        self.running = True # 循环检测任务开关 
        self.move_base_status = 1 # 导航状态 1 是还在运动中，3是导航完毕
        self.pick_location_time = rospy.get_param('/pick_location_time', 3) # map节点名
        self.up_ramp_time = rospy.get_param('/up_ramp_time', 3.5) # map节点名


        rospy.Service('~pick', Trigger, self.start_pick_callback) # 夹取测试
        rospy.Service('~place', Trigger, self.start_place_callback) # 放置测试
        rospy.Service('~detect', Trigger, self.start_detect_callback) # 检测测试
        rospy.Service('~back', Trigger, self.start_back_callback) # 回到起始点测试
        rospy.Service('~test', Trigger, self.test_callback) # 不通过语音识别启动
        rospy.Service('~aligning', Trigger, self.start_aligning_callback) # 不通过语音识别启动
        
        rospy.set_param('~target_shape', 'None') # 设置目标形状
        rospy.set_param('~status', 'start') # 设置状态
        
        self.language = os.environ['ASR_LANGUAGE'] # 读取语言
        self.costmap = '/move_base/local_costmap/costmap' # costmap节点名
        self.map_frame = rospy.get_param('~map_frame', '/map') # map节点名
        self.slope_surface = rospy.get_param('~slope_surface', True) # map节点名
        self.target_yolo_timeout = float(rospy.get_param('/target_yolo_timeout', 12.0))
        self._init_voice_player()
        self.target_yolo_grace_time = float(rospy.get_param('/target_yolo_grace_time', 3.0))
        self.pick_timeout = float(rospy.get_param('/pick_timeout', 15.0))
        self.scene_card_enabled = rospy.get_param('/scene_card_enabled', True)
        self.scene_card_timeout = float(rospy.get_param('/scene_card_timeout', 5.0))
        self.scene_card_grace_time = float(rospy.get_param('/scene_card_grace_time', 3.0))
        self.scene_card_hold_time = float(rospy.get_param('/scene_card_hold_time', 0.8))
        self.scene_card_waypoints = rospy.get_param('/scene_card_waypoints', [
            [1.5, -0.3, 90],
            [1.32, -3.19, 0],
            [0.42, -3.185, -181],
        ])
        self.scene_card_results = ['unknown', 'unknown', 'unknown']
        self.current_pose = None
        self.current_goal = None
        self.move_base_status_text = ''
        self.arm_retract_wait_timeout = float(rospy.get_param('/arm_retract_wait_timeout', 2.0))
        self.nav_adjust_timeout = float(rospy.get_param('/nav_adjust_timeout', 3.0))
        self.nav_adjust_xy_tolerance = float(rospy.get_param('/nav_adjust_xy_tolerance', 0.03))
        self.nav_adjust_yaw_tolerance = float(rospy.get_param('/nav_adjust_yaw_tolerance', 0.08))
        self.nav_retry_count = int(rospy.get_param('/nav_retry_count', 2))
        self.nav_retry_no_progress_time = float(rospy.get_param('/nav_retry_no_progress_time', 8.0))
        self.nav_retry_progress_epsilon = float(rospy.get_param('/nav_retry_progress_epsilon', 0.03))
        self.pick_retreat_enabled = rospy.get_param('/pick_retreat_enabled', True)
        self.pick_retreat_speed = float(rospy.get_param('/pick_retreat_speed', 0.6))
        self.pick_retreat_duration = float(rospy.get_param('/pick_retreat_duration', 1.6))
        self.pick_retreat_settle_time = float(rospy.get_param('/pick_retreat_settle_time', 0.08))
        # 麦轮运动控制节点
        self.mecanum_pub = rospy.Publisher('/controller/cmd_vel', Twist, queue_size=1)
        # 舵机控制
        self.joints_pub = rospy.Publisher('/servo_controllers/port_id_1/multi_id_pos_dur', MultiRawIdPosDur, queue_size=1)
        # 等待舵机节点开启
        while not rospy.is_shutdown():
            try:
                if rospy.get_param('/servo_manager/init_finish') and rospy.get_param(
                        '/joint_states_publisher/init_finish'):
                    break
            except:
                rospy.sleep(0.1)
        # 初始状态 
        bus_servo_control.set_servos(self.joints_pub, 2, ((1, 500), (2, 760), (3, 15), (4, 150), (5, 500), (10, 200)))
        rospy.sleep(2)
        # 导航点发布
        self.goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1)
        self.cancel_goal_pub = rospy.Publisher('/move_base/cancel', GoalID, queue_size=1)
        self.clear_costmaps_srv = rospy.ServiceProxy('/move_base/clear_costmaps', Empty)
        # 订阅路径规划返回话题
        rospy.Subscriber('/move_base/result', MoveBaseActionResult, self.move_callback)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.amcl_callback)
        # 订阅语音识别节点
        # self.buzzer_pub = rospy.Publisher('/ros_robot_controller/set_buzzer', BuzzerState, queue_size=1)
        # 等待语音识别节点启动
        while not rospy.is_shutdown():
            try:
                if rospy.get_param('/voice_control/init_finish'):
                    break
            except:
                rospy.sleep(0.1)

        self.preload_yolo_model('/yolov5/preload', 'target yolo', timeout=8.0)
        self.preload_yolo_model('/yolov5_scene_card/preload', 'scene card', timeout=8.0)
        self.vc_sub = rospy.Subscriber('/asr_node/voice_words', String, self.words_callback)
        rospy.loginfo('唤醒口令: 小迈小迈')
        rospy.loginfo('唤醒后15秒内可以不用再唤醒(No need to wake up within 15 seconds after waking up)')
        rospy.loginfo('控制指令: 开始执行任务 / 开始安全任务')
        # 等待导航启动
        rospy.wait_for_message(self.costmap, OccupancyGrid)
        
        self.play('running')
        signal.signal(signal.SIGINT, self.shutdown) 
        #开始任务
        self.run()

    #不通过语音进行识别
    def test_callback(self,msg):
        self.words = '开始安全任务'
        return TriggerResponse(success=True)
    #夹取测试
    def start_pick_callback(self,msg):
        rospy.ServiceProxy('/shape_recognition/start', Trigger)() #启动夹取节点
        rospy.ServiceProxy('/shape_recognition/pick', Trigger)()  #开始夹取
        rospy.sleep(0.5)
        pick_ok = self.wait_pick_status()
        if pick_ok:
            self.play('7')
        rospy.ServiceProxy('/shape_recognition/stop', Trigger)() # 暂停夹取

        return TriggerResponse(success=pick_ok)
    #放置测试
    def start_place_callback(self,msg):
        self.control(0,0,1,"place") #导航并进行放置
        return TriggerResponse(success=True)

    def start_detect_callback(self,msg):
        self.control(0,0,1,"detect") #导航并进行检测
        return TriggerResponse(success=True)

    def start_aligning_callback(self,msg):
        rospy.ServiceProxy('/position_correction/start', Trigger)() #启动对齐
        # self.play('6')
        rospy.ServiceProxy('/position_correction/' + 'pick' + "_1", Trigger)() # 夹取对齐
        rospy.sleep(0.1)
        self.wait_correction_status()
        rospy.ServiceProxy('/position_correction/' + 'pick' + "_2", Trigger)() # 夹取动作
        rospy.sleep(0.1)
        self.wait_correction_status()
        twist = Twist()
        twist.linear.x = 0.05
        self.mecanum_pub.publish(twist)
        rospy.sleep(float(self.pick_location_time[0]))
        twist = Twist()
        self.mecanum_pub.publish(twist)
        return TriggerResponse(success=True)

    def start_back_callback(self,msg):
        self.control(0,0,1,"back") # 导航并进行回到起始点
        rospy.ServiceProxy('/ramp/start', Trigger)() #启动坡道对齐
        rospy.ServiceProxy('/ramp/up', Trigger)() #开始进行坡道对齐
        rospy.sleep(0.1)
        self.wait_ramp_status()
        twist = Twist()
        twist.linear.x = -0.3
        self.mecanum_pub.publish(twist)
        rospy.sleep(1.2)
        self.mecanum_pub.publish(Twist())
        return TriggerResponse(success=True)

    def _init_voice_player(self):
        self.voice_queue = queue.Queue()
        self.voice_accepting = True
        self.voice_thread = threading.Thread(target=self._voice_worker)
        self.voice_thread.daemon = True
        self.voice_thread.start()

    def _voice_worker(self):
        while not rospy.is_shutdown():
            try:
                item = self.voice_queue.get(timeout=0.2)
            except queue.Empty:
                if not self.voice_accepting:
                    break
                continue

            try:
                if item is None:
                    break
                name, language = item
                voice_play.play(name, language=language)
            except Exception as e:
                rospy.logwarn('play voice failed: %s, error: %s', item, e)
            finally:
                self.voice_queue.task_done()

    def play_blocking(self, name):
        voice_play.play(name, language=self.language)

    def play(self, name):
        if not hasattr(self, 'voice_queue'):
            self.play_blocking(name)
            return
        if not self.voice_accepting:
            return
        self.voice_queue.put((name, self.language))

    def shutdown(self, signum, frame):
        self.running = False
        self.voice_accepting = False
        if hasattr(self, 'voice_queue'):
            try:
                self.voice_queue.put_nowait(None)
            except Exception:
                pass
        rospy.loginfo('shutdown')
        rospy.signal_shutdown('shutdown')
    #进行语音识别
    def words_callback(self, msg):
        self.words = json.dumps(msg.data, ensure_ascii=False)[1:-1]
        if self.language == 'Chinese':
            self.words = self.words.replace(' ', '')
        print('words:', self.words)

        if self.words is not None and self.words not in ['唤醒成功(wake-up-success)', '休眠(Sleep)', '失败5次(Fail-5-times)',
                                                         '失败10次(Fail-10-times']:
            pass
        elif self.words == '唤醒成功(wake-up-success)':
            self.play('awake')
        elif self.words == '休眠(Sleep)':
            msg = BuzzerState()
            msg.freq = 1900
            msg.on_time = 0.05
            msg.off_time = 0.01
            msg.repeat = 1
            self.buzzer_pub.publish(msg)
    #进行导航状态检测
    def move_callback(self, msg):
        print(msg)
        try:
            if msg.status.status in (3, 4, 5):
                self.move_base_status = msg.status.status
                self.move_base_status_text = msg.status.text
            else :
                self.move_base_status = 1
        except:
            self.move_base_status = 1
    #设置的导航点
    def amcl_callback(self, msg):
        self.current_pose = msg.pose.pose

    def cancel_move_base_goal(self):
        self.cancel_goal_pub.publish(GoalID())
        rospy.sleep(0.05)

    def clear_move_base_costmaps(self):
        try:
            self.clear_costmaps_srv()
            rospy.sleep(0.1)
            return True
        except Exception as e:
            rospy.logwarn('clear costmaps failed: %s', str(e))
            return False

    def republish_current_goal(self):
        if self.current_goal is None:
            return False
        self.move_base_status = 1
        self.current_goal.header.stamp = rospy.Time.now()
        self.goal_pub.publish(self.current_goal)
        return True

    def _goal_distance_and_yaw_error(self, goal):
        if self.current_pose is None or goal is None:
            return None, None
        dx = self.current_pose.position.x - goal.pose.position.x
        dy = self.current_pose.position.y - goal.pose.position.y
        distance = math.sqrt(dx * dx + dy * dy)
        current_yaw = qua2yaw(self.current_pose.orientation)
        goal_yaw = qua2yaw(goal.pose.orientation)
        return distance, abs(normalize_angle(current_yaw - goal_yaw))

    def _is_near_goal(self, goal, xy_tolerance, yaw_tolerance):
        distance, yaw_error = self._goal_distance_and_yaw_error(goal)
        if distance is None:
            return False
        return distance <= xy_tolerance and yaw_error <= yaw_tolerance

    def wait_arm_retracting(self, timeout=None):
        if timeout is None:
            timeout = self.arm_retract_wait_timeout
        deadline = time.time() + timeout
        while not rospy.is_shutdown():
            shape_retracting = rospy.get_param('/shape_recognition/arm_retracting', False)
            correction_retracting = rospy.get_param('/position_correction/arm_retracting', False)
            if not shape_retracting and not correction_retracting:
                return True
            if time.time() >= deadline:
                rospy.logwarn(
                    'arm retract wait timeout: shape=%s position=%s',
                    shape_retracting,
                    correction_retracting
                )
                return False
            rospy.sleep(0.05)

    def stop_chassis(self, repeat=3, interval=0.05):
        for _ in range(repeat):
            self.mecanum_pub.publish(Twist())
            rospy.sleep(interval)

    def retreat_after_pick(self, pick_name):
        if not self.pick_retreat_enabled:
            return

        speed = abs(self.pick_retreat_speed)
        duration = max(0.0, self.pick_retreat_duration)
        if speed <= 0.0 or duration <= 0.0:
            return

        rospy.loginfo('pick retreat: task=%s speed=%.2f duration=%.2f', pick_name, speed, duration)
        self.cancel_move_base_goal()
        twist = Twist()
        twist.linear.x = -speed
        deadline = time.time() + duration
        while not rospy.is_shutdown() and time.time() < deadline:
            self.mecanum_pub.publish(twist)
            rospy.sleep(0.05)

        self.stop_chassis(repeat=2, interval=0.03)
        if self.pick_retreat_settle_time > 0:
            rospy.sleep(self.pick_retreat_settle_time)

    def nav_position(self,x,y,w):
        self.stop_chassis(repeat=2, interval=0.03)
        self.clear_move_base_costmaps()
        self.move_base_status = 1
        self.move_base_status_text = ''
        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = rospy.Time.now()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation = rpy2qua(math.radians(0),math.radians(0),math.radians(w))
        self.current_goal = pose
        self.goal_pub.publish(pose)
    #等到导航状态
    def wait_nav_status(self, task_name='nav'):
        adjust_start = None
        retries = 0
        best_distance = None
        last_progress_time = time.time()
        while not rospy.is_shutdown():
            if self.move_base_status == 3 :
                self.move_base_status = 1
                return True

            distance, yaw_error = self._goal_distance_and_yaw_error(self.current_goal)
            now = time.time()
            if distance is not None:
                if best_distance is None or distance < best_distance - self.nav_retry_progress_epsilon:
                    best_distance = distance
                    last_progress_time = now

            near_goal = (
                distance is not None
                and distance <= self.nav_adjust_xy_tolerance
                and yaw_error <= self.nav_adjust_yaw_tolerance
            )

            should_retry = False
            retry_reason = ''
            if self.move_base_status in (4, 5):
                if near_goal:
                    adjust_start = adjust_start or now
                else:
                    should_retry = True
                    retry_reason = 'move_base status %d %s' % (self.move_base_status, self.move_base_status_text)
            elif (
                distance is not None
                and not near_goal
                and now - last_progress_time >= self.nav_retry_no_progress_time
            ):
                should_retry = True
                retry_reason = 'no progress'

            if should_retry:
                if retries < self.nav_retry_count:
                    retries += 1
                    rospy.logwarn(
                        'nav retry %d/%d: task=%s reason=%s distance=%.3f yaw_error=%.3f',
                        retries,
                        self.nav_retry_count,
                        task_name,
                        retry_reason,
                        distance if distance is not None else -1.0,
                        yaw_error if yaw_error is not None else -1.0
                    )
                    self.cancel_move_base_goal()
                    self.stop_chassis(repeat=2, interval=0.03)
                    self.clear_move_base_costmaps()
                    self.republish_current_goal()
                    best_distance = distance
                    last_progress_time = now
                    adjust_start = None
                    rospy.sleep(0.3)
                    continue
                rospy.logerr(
                    'nav failed after retries: task=%s status=%d text=%s distance=%s yaw_error=%s',
                    task_name,
                    self.move_base_status,
                    self.move_base_status_text,
                    str(distance),
                    str(yaw_error)
                )
                self.stop_chassis()
                self.move_base_status = 1
                return False

            if near_goal:
                if adjust_start is None:
                    adjust_start = now
                elif now - adjust_start >= self.nav_adjust_timeout:
                    rospy.logwarn(
                        'nav adjust timeout, continue next step: task=%s distance=%.3f yaw_error=%.3f',
                        task_name,
                        distance,
                        yaw_error
                    )
                    self.cancel_move_base_goal()
                    self.stop_chassis()
                    self.move_base_status = 1
                    return True
            else:
                adjust_start = None
            rospy.sleep(0.1)
        return False

    def wait_correction_status(self):
        while True:
            correction_status = rospy.get_param('/position_correction/status',"stop")
            print('correction_status:',correction_status)
            if correction_status == "stop":
                break
            else:
                rospy.sleep(0.3)
    #等待上下坡状态
    def wait_ramp_status(self):
        while True:
            correction_status = rospy.get_param('/ramp/status',"stop")
            print('ramp:',correction_status)
            if correction_status == "stop":
                break
            else:
                rospy.sleep(0.3)
    #等到夹取状态
    def wait_pick_status(self):
        deadline = time.time() + self.pick_timeout
        next_log_time = 0.0
        while not rospy.is_shutdown():
            pick_status = rospy.get_param('/shape_recognition/status',"start")
            if pick_status == "stop":
                rospy.set_param('/shape_recognition/status',"start")
                return True

            now = time.time()
            if now >= next_log_time:
                print('grab_status:',pick_status)
                next_log_time = now + 1.0
            if now >= deadline:
                rospy.logerr('pick timeout after %.1fs, stop shape recognition', self.pick_timeout)
                self.call_trigger('/shape_recognition/stop', timeout=1.0)
                rospy.set_param('/shape_recognition/status',"start")
                return False
            rospy.sleep(0.3)
        return False
    #等待识别形状
    def wait_yolo_status(self):
        return self.wait_param_value('/yolov5/shape', 5.0, 'yolo_shape')

    def call_trigger(self, service_name, timeout=3.0):
        try:
            rospy.wait_for_service(service_name, timeout=timeout)
            response = rospy.ServiceProxy(service_name, Trigger)()
            if hasattr(response, 'success') and not response.success:
                rospy.logwarn('call service %s returned false: %s', service_name, response.message)
                return False
            return True
        except Exception as e:
            rospy.logwarn('call service %s failed: %s', service_name, e)
            return False

    def preload_yolo_model(self, service_name, label, timeout=3.0):
        rospy.loginfo('preload %s model: %s', label, service_name)
        if self.call_trigger(service_name, timeout=timeout):
            rospy.loginfo('preload %s model finished', label)
            return True
        rospy.logwarn('preload %s model failed, will try loading on demand', label)
        return False

    def wait_param_value(self, param_name, timeout, label='param'):
        deadline = time.time() + float(timeout)
        next_log_time = 0.0
        while not rospy.is_shutdown() and time.time() < deadline:
            value = rospy.get_param(param_name, 'None')
            if value not in (None, '', 'None'):
                print('%s:' % label, value)
                return value
            now = time.time()
            if now >= next_log_time:
                print('%s:' % label, value)
                next_log_time = now + 1.0
            rospy.sleep(0.2)
        rospy.logwarn('wait %s timeout, param=%s', label, param_name)
        return None

    def detect_yolo_param(self, start_service, result_param, stop_service=None, timeout=5.0, label='yolo'):
        rospy.set_param(result_param, 'None')
        if not self.call_trigger(start_service):
            return None
        result = self.wait_param_value(result_param, timeout, label)
        if stop_service:
            self.call_trigger(stop_service, timeout=1.0)
        return result

    def detect_target_shape(self):
        if self.slope_surface is not True:
            self.play('reached_explosion-proof_warehouse')
        else:
            self.play('2')

        rospy.sleep(0.1)
        shape_param = '/yolov5/shape'
        rospy.set_param(shape_param, 'None')
        if self.call_trigger('/yolov5/start'):
            shape = self.wait_param_value(shape_param, self.target_yolo_timeout, 'yolo_shape')
            if shape is None:
                rospy.logwarn('target shape timeout, checking late result before stop')
                shape = self.wait_param_value(shape_param, self.target_yolo_grace_time, 'yolo_shape_late')
            self.call_trigger('/yolov5/stop', timeout=1.0)
        else:
            shape = None
        if shape is None:
            rospy.logwarn('target shape detect timeout, fallback to box')
            shape = 'box'

        if self.slope_surface is not True:
            if shape == "cube":
                self.play('ruled_out_cuboid_explosive')
            elif shape == "box":
                self.play('ruled_out_cube_explosive')
            else:
                self.play('ruled_out_cylinder_explosive')
        else:
            if shape == "cube":
                self.play('3')
            elif shape == "box":
                self.play('4')
            else:
                self.play('5')

        rospy.set_param('/shape_recognition/target_shape', shape)
        rospy.sleep(1)
        return shape

    def detect_scene_card(self):
        result_param = '/yolov5_scene_card/shape'
        rospy.set_param(result_param, 'None')
        if not self.call_trigger('/yolov5_scene_card/start'):
            return None

        result = self.wait_param_value(result_param, self.scene_card_timeout, 'scene_card')
        self.call_trigger('/yolov5_scene_card/stop', timeout=1.0)
        if result is not None:
            return result

        rospy.logwarn('scene card timeout, checking late result after stop')
        return self.wait_param_value(result_param, self.scene_card_grace_time, 'scene_card_late')

    def run_scene_card_point(self, index):
        if not self.scene_card_enabled:
            return 'unknown'

        while len(self.scene_card_results) < 3:
            self.scene_card_results.append('unknown')

        if index < 1 or index > 3 or index > len(self.scene_card_waypoints):
            rospy.logwarn('invalid scene card index %d', index)
            if 1 <= index <= 3:
                self.scene_card_results[index - 1] = 'unknown'
            return 'unknown'

        waypoint = self.scene_card_waypoints[index - 1]
        try:
            x, y, w = waypoint
        except Exception:
            rospy.logwarn('invalid scene card waypoint %d: %s', index, waypoint)
            self.scene_card_results[index - 1] = 'unknown'
            return 'unknown'

        self.nav_position(float(x), float(y), float(w))
        rospy.sleep(0.1)
        if not self.wait_nav_status('scene_card%d' % index):
            self.scene_card_results[index - 1] = 'unknown'
            rospy.logwarn('scene card %d navigation failed, mark unknown', index)
            return 'unknown'
        rospy.sleep(self.scene_card_hold_time)
        label = self.detect_scene_card() or 'unknown'
        self.scene_card_results[index - 1] = label
        rospy.loginfo('scene card %d: %s', index, label)
        return label

    def run_scene_card_task(self):
        if not self.scene_card_enabled:
            self.scene_card_results = ['unknown', 'unknown', 'unknown']
            return self.scene_card_results

        self.scene_card_results = ['unknown', 'unknown', 'unknown']
        for index in range(1, 4):
            self.run_scene_card_point(index)
        return self.scene_card_results

    def play_scene_card_results(self, results=None):
        if not self.scene_card_enabled:
            return
        if results is None:
            results = self.scene_card_results

        for index in range(1, 4):
            label = 'unknown'
            if index <= len(results) and results[index - 1]:
                label = results[index - 1]
            self.play('scene_card/card%d_%s' % (index, label))
            rospy.sleep(0.2)
    #总控制，x，y 为坐标
    #          x
    #       y    -y
    #         -x 
    # w为角度
    #        
    #     左：w    右：-w
    # set_status 为控制小车任务 pick、place、detect、back
    def control(self,x,y,w,set_status, do_nav=True):
        nav_ok = True
        if do_nav:
            self.nav_position(x,y,w) #导航
            rospy.sleep(0.1)
            nav_ok = self.wait_nav_status(set_status)
            if not nav_ok:
                rospy.logerr('navigation failed, skip task action: %s', set_status)
                return False
        else:
            self.stop_chassis(repeat=2, interval=0.03)
            rospy.loginfo('skip navigation for %s, reuse current waypoint', set_status)
        if set_status in ('pick1', 'pick2', 'place'):
            self.wait_arm_retracting()
        if set_status == 'pick1' : #夹取
            set_status = "pick"
            rospy.ServiceProxy('/position_correction/start', Trigger)() #启动对齐
            #self.play('6')
            #rospy.ServiceProxy('/position_correction/' + set_status + "_1", Trigger)() # 夹取对齐
            rospy.sleep(0.1)
            self.wait_correction_status()
            rospy.ServiceProxy('/position_correction/' + set_status + "_2", Trigger)() # 夹取动作
            rospy.sleep(0.1)
            self.wait_correction_status()
            twist = Twist()
            twist.linear.x = 0.18
            self.mecanum_pub.publish(twist)
            rospy.sleep(1.16)
            self.mecanum_pub.publish(Twist())
            rospy.ServiceProxy('/position_correction/stop', Trigger)() # 停止对齐
            self.call_trigger('/yolov5/stop', timeout=1.0)
            rospy.ServiceProxy('/shape_recognition/start', Trigger)() # 启动夹取话题
            rospy.ServiceProxy('/shape_recognition/' + set_status, Trigger)() #开始夹取
            rospy.sleep(0.1)
            pick_ok = self.wait_pick_status()
            
            rospy.ServiceProxy('/shape_recognition/stop', Trigger)() #关闭夹取话题
            self.retreat_after_pick('pick1')
            if pick_ok:
                self.play('7')
            else:
                rospy.logwarn('pick1 failed or timeout, continue safe retreat')
        elif set_status == 'pick2' : #夹取
            set_status = "pick"
            rospy.ServiceProxy('/position_correction/start', Trigger)() #启动对齐
            #self.play('6')
            #rospy.ServiceProxy('/position_correction/' + set_status + "_1", Trigger)() # 夹取对齐
            rospy.sleep(0.1)
            self.wait_correction_status()
            rospy.ServiceProxy('/position_correction/' + set_status + "_2", Trigger)() # 夹取动作
            rospy.sleep(0.1)
            self.wait_correction_status()
            twist = Twist()
            twist.linear.x = 0.18
            self.mecanum_pub.publish(twist)
            rospy.sleep(1.16)
            self.mecanum_pub.publish(Twist())
            rospy.ServiceProxy('/position_correction/stop', Trigger)() # 停止对齐
            self.call_trigger('/yolov5/stop', timeout=1.0)
            rospy.ServiceProxy('/shape_recognition/start', Trigger)() # 启动夹取话题
            rospy.ServiceProxy('/shape_recognition/' + set_status, Trigger)() #开始夹取
            rospy.sleep(0.01)
            pick_ok = self.wait_pick_status()
            
            rospy.ServiceProxy('/shape_recognition/stop', Trigger)() #关闭夹取话题
            self.retreat_after_pick('pick2')
            if pick_ok:
                self.play('7')
            else:
                rospy.logwarn('pick2 failed or timeout, continue safe retreat')
        elif set_status == "place" : #放置
            # rospy.ServiceProxy('/position_correction/start', Trigger)()
            # self.play('8')
            # rospy.ServiceProxy('/position_correction/' + set_status + "_1" , Trigger)()
            # rospy.sleep(1)
            # self.wait_correction_status()

            # rospy.ServiceProxy('/position_correction/' + set_status + "_2" , Trigger)()
            # rospy.sleep(1)
            # self.wait_correction_status()
            rospy.ServiceProxy('/position_correction/' + set_status + "_3" , Trigger)() #放置物体
            rospy.sleep(0.2)
            self.wait_correction_status()
            self.play('9')
            # twist = Twist()
            # twist.angular.z = -1
            # self.mecanum_pub.publish(twist)
            # rospy.sleep(2.5)
            # self.mecanum_pub.publish(Twist())
            # rospy.ServiceProxy('/position_correction/stop', Trigger)()
        elif set_status == "detect" : #检测
            self.detect_target_shape()
            rospy.sleep(0.1)
        elif set_status == "back" : #回出发点
            rospy.set_param('~status', 'stop')
            #self.play('10')
            if self.slope_surface:
                #rospy.ServiceProxy('/ramp/up', Trigger)() #开始进行坡道对齐

                #self.wait_ramp_status()
                twist = Twist()
                twist.linear.x = -0.5
                self.mecanum_pub.publish(twist)
                rospy.sleep(2.06)
                self.mecanum_pub.publish(Twist())


    def run(self):
        while not rospy.is_shutdown() and self.running: 
            # print(self.words)
            if self.words is not None :
                if self.slope_surface is not True:
                    str_data = "开始安全任务"
                else:
                    str_data = "开始执行任务"
                    
                if self.words == str_data:
                    print('>>>>>>>>>>>>>>>>>>>> 开始任务 <<<<<<<<<<<<<<<<<')
                    self.vc_sub.unregister() #注销语音识别话题
                    # self.buzzer_pub.unregister()
                    #if self.slope_surface is not True:
                    #    self.play('start_security_mission')
                    #else:
                    self.play('1')
                    twist = Twist()
                    twist.linear.x = 0.625
                    self.mecanum_pub.publish(twist)
                    rospy.sleep(1.32)
                    twist = Twist()
                    twist.angular.z = -1.5
                    self.mecanum_pub.publish(twist)
                    rospy.sleep(0.28)
                    twist = Twist()
                    twist.linear.x = 0.625
                    self.mecanum_pub.publish(twist)
                    rospy.sleep(1.3)
                    twist = Twist()
                    twist.angular.z = 1.5
                    self.mecanum_pub.publish(twist)
                    rospy.sleep(1.2)
                    self.mecanum_pub.publish(Twist())
                    print("go")
                    self.move_base_status = 1
                    self.detect_target_shape()
                    self.scene_card_results = ['unknown', 'unknown', 'unknown']
                    self.run_scene_card_point(1)
                    self.run_scene_card_point(2)
                    self.control(1.32,  -3.190,    0,   "pick1")  # 进行夹取
                    self.control(1.61,  -0.168,    45,  "place") # 进行放置
                    self.run_scene_card_point(3)
                    self.control(0.42,  -3.185,   -181,"pick2", do_nav=False)  # 进行夹取
                    self.control(1.61,  -0.168,   45,  "place") # 进行放置
                    # rospy.ServiceProxy('/yolov5/stop', Trigger)()
                    #rospy.ServiceProxy('/position_correction/colse', Trigger)() #关闭对齐节点
                    rospy.ServiceProxy('/shape_recognition/colse', Trigger)()   #关闭夹取节点
                    #if self.slope_surface:
                        #rospy.ServiceProxy('/ramp/start', Trigger)() #启动坡道对齐
                    self.control(0.995 ,-0.007, 0,"back") #回到起始点
                    self.play_scene_card_results()
                    self.play('11')
                    #else:
                        #self.control(0.945 ,-0.02,  5,"back") #回到起始点
                        #twist = Twist()
                        #twist.linear.y = 0
                        #self.mecanum_pub.publish(twist)
                        #rospy.sleep(0.01)
                        #self.mecanum_pub.publish(Twist())
                        #self.play('mission_accomplished')
                    print('>>>>>>>>>>>>>>>>>>>> 结束任务<<<<<<<<<<<<<<<<<')
                elif self.words == '休眠(Sleep)':
                    rospy.sleep(0.01)
                self.words = None
            else:
                rospy.sleep(0.01)

        self.mecanum_pub.publish(Twist())

if __name__ == "__main__":
    VoiceControlNavNode('voice_control_nav')
