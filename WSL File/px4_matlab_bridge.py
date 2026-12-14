#!/usr/bin/env python3
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)

from std_msgs.msg import Float64MultiArray, Bool

from px4_msgs.msg import (
    VehicleAttitude,
    VehicleAngularVelocity,
    VehicleLocalPosition,
    VehicleAttitudeSetpoint,
    VehicleRatesSetpoint,
    VehicleThrustSetpoint,
    VehicleTorqueSetpoint,
    TrajectorySetpoint,
    VehicleControlMode
)


# ============================================================
# 1. UTILITY FUNCTIONS
# ============================================================

def quat_to_euler(q):
    w, x, y, z = map(float, q)

    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = 2.0 * (w * y - z * x)
    pitch = (
        math.copysign(math.pi / 2.0, sinp)
        if abs(sinp) >= 1.0
        else math.asin(sinp)
    )

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)

    return [roll, pitch, yaw]


def body_rate_to_euler_rate(p, q, r, roll, pitch):
    """Chuyển vận tốc góc hệ thân FRD (p, q, r) sang vận tốc góc Euler hệ NED (ZYX)."""
    s_phi = math.sin(roll)
    c_phi = math.cos(roll)
    c_theta = math.cos(pitch)

    # Tránh chia cho 0 tại gimbal lock (pitch = +-90 deg)
    if abs(c_theta) < 1e-4:
        c_theta = math.copysign(1e-4, c_theta) if c_theta != 0.0 else 1e-4

    t_theta = math.sin(pitch) / c_theta

    d_roll  = p + (q * s_phi + r * c_phi) * t_theta
    d_pitch = q * c_phi - r * s_phi
    d_yaw   = (q * s_phi + r * c_phi) / c_theta

    return [d_roll, d_pitch, d_yaw]


def make_array(values):
    # Tối ưu: Tránh vòng lặp ép kiểu nếu không cần thiết
    msg = Float64MultiArray()
    msg.data = values
    return msg


def valid_values(values):
    return all(math.isfinite(v) for v in values)


# ============================================================
# 2. PX4 - MATLAB/SIMULINK BRIDGE
# ============================================================

class Px4MatlabBridge(Node):

    def __init__(self):
        super().__init__('px4_matlab_bridge')

        # ----------------------------------------------------
        # QoS CONFIGURATION (TỐI ƯU HÓA)
        # ----------------------------------------------------

        # QoS cho giao tiếp nội bộ PX4 (Luôn giữ Best Effort)
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # QoS Tần số cao (Sensor, Control) -> Dùng Best Effort để chống nghẽn
        sim_fast_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # QoS Tần số thấp (Status, Flags) -> Dùng Reliable để đảm bảo không mất
        sim_reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # ----------------------------------------------------
        # TIMESTAMP / WATCHDOG & STATE CACHE
        # ----------------------------------------------------

        self.px4_ts = 0
        self.px4_rx_steady_ns = None
        self.px4_timeout_sec = 1

        # Lưu góc Euler [roll, pitch, yaw] mới nhất để chuyển đổi att_rate
        self.latest_att = [0.0, 0.0, 0.0]

        # ----------------------------------------------------
        # MONITORING
        # ----------------------------------------------------

        self.topic_stats = {
            'vehicle_attitude': 0,
            'vehicle_angular_velocity': 0,
            'vehicle_local_position': 0,
            'vehicle_attitude_setpoint': 0,
            'vehicle_rates_setpoint': 0,
            'trajectory_setpoint': 0,
            'vehicle_control_mode': 0,
            'torque_cmd': 0,
            'thrust_cmd': 0,
        }

        self.monitor_start = time.monotonic()

        # ----------------------------------------------------
        # PUBLISHERS: PX4 -> SIMULINK
        # ----------------------------------------------------

        # Các topic sensor cập nhật nhanh dùng sim_fast_qos
        self.pub_att = self.create_publisher(Float64MultiArray, '/simulink/att', sim_fast_qos)
        self.pub_att_rate = self.create_publisher(Float64MultiArray, '/simulink/att_rate', sim_fast_qos)
        self.pub_pos = self.create_publisher(Float64MultiArray, '/simulink/pos', sim_fast_qos)
        self.pub_vel = self.create_publisher(Float64MultiArray, '/simulink/vel', sim_fast_qos)
        self.pub_acc = self.create_publisher(Float64MultiArray, '/simulink/acc', sim_fast_qos)
        # Time-base diagnostics only (not read by the Simulink model): [px4_t_s, wall_t_s], one per vehicle_local_position
        self.pub_px4_time = self.create_publisher(Float64MultiArray, '/simulink/px4_time', sim_fast_qos)
        self.pub_att_sp = self.create_publisher(Float64MultiArray, '/simulink/att_sp', sim_fast_qos)
        self.pub_att_rate_sp = self.create_publisher(Float64MultiArray, '/simulink/att_rate_sp', sim_fast_qos)
        self.pub_thrust_sp = self.create_publisher(Float64MultiArray, '/simulink/thrust_sp', sim_fast_qos)
        
        self.pub_pos_sp = self.create_publisher(Float64MultiArray, '/simulink/pos_sp', sim_fast_qos)
        self.pub_vel_sp = self.create_publisher(Float64MultiArray, '/simulink/vel_sp', sim_fast_qos)
        self.pub_acc_sp = self.create_publisher(Float64MultiArray, '/simulink/acc_sp', sim_fast_qos)
        self.pub_yaw_sp = self.create_publisher(Float64MultiArray, '/simulink/yaw_sp', sim_fast_qos)
        self.pub_yawspeed_sp = self.create_publisher(Float64MultiArray, '/simulink/yawspeed_sp', sim_fast_qos)

        # Trạng thái tĩnh/hiếm cập nhật dùng sim_reliable_qos
        self.pub_armed = self.create_publisher(Bool, '/simulink/armed', sim_reliable_qos)

        # ----------------------------------------------------
        # SUBSCRIBERS: PX4 -> BRIDGE
        # ----------------------------------------------------

        self.create_subscription(VehicleAttitude, '/fmu/out/vehicle_attitude', self.cb_att, px4_qos)
        self.create_subscription(VehicleAngularVelocity, '/fmu/out/vehicle_angular_velocity', self.cb_rate, px4_qos)
        self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.cb_pos, px4_qos)
        self.create_subscription(VehicleAttitudeSetpoint, '/fmu/out/vehicle_attitude_setpoint', self.cb_att_sp, px4_qos)
        self.create_subscription(VehicleRatesSetpoint, '/fmu/out/vehicle_rates_setpoint', self.cb_att_rate_sp, px4_qos)
        self.create_subscription(TrajectorySetpoint, '/fmu/out/trajectory_setpoint', self.cb_trajectory_sp, px4_qos)
        self.create_subscription(VehicleControlMode, '/fmu/out/vehicle_control_mode', self.cb_control_mode, px4_qos)

        # ----------------------------------------------------
        # PUBLISHERS: SIMULINK -> PX4
        # ----------------------------------------------------
        
        self.pub_torque = self.create_publisher(VehicleTorqueSetpoint, '/fmu/in/vehicle_torque_setpoint', px4_qos)
        self.pub_thrust = self.create_publisher(VehicleThrustSetpoint, '/fmu/in/vehicle_thrust_setpoint', px4_qos)

        # ----------------------------------------------------
        # SUBSCRIBERS: SIMULINK -> BRIDGE
        # ----------------------------------------------------

        # Tín hiệu điều khiển từ Simulink phải là Best Effort để tránh phản hồi ACK
        self.create_subscription(Float64MultiArray, '/simulink/torque_cmd', self.cb_torque, sim_fast_qos)
        self.create_subscription(Float64MultiArray, '/simulink/thrust_cmd', self.cb_thrust, sim_fast_qos)

        # ----------------------------------------------------
        # MONITORING TIMER
        # ----------------------------------------------------

        self.monitor_timer = self.create_timer(5.0, self.cb_monitor)
        self.get_logger().info('PX4-MATLAB Bridge started (Optimized QoS).')


    def update_px4_timestamp(self, timestamp):
        timestamp = int(timestamp)
        if timestamp <= 0: return
        if timestamp < self.px4_ts: return
        self.px4_ts = timestamp
        self.px4_rx_steady_ns = time.monotonic_ns()


    def get_current_px4_timestamp(self):
        if self.px4_rx_steady_ns is None: return None
        elapsed_ns = (time.monotonic_ns() - self.px4_rx_steady_ns)
        elapsed_sec = elapsed_ns * 1e-9
        if elapsed_sec > self.px4_timeout_sec: return None
        elapsed_us = elapsed_ns // 1000
        return int(self.px4_ts + elapsed_us)


    def record_topic(self, topic_name):
        self.topic_stats[topic_name] += 1


    def cb_monitor(self):
        now = time.monotonic()
        elapsed = now - self.monitor_start
        if elapsed <= 0: return

        active_topics = []
        for name, count in self.topic_stats.items():
            if count > 0:
                frequency = count / elapsed
                active_topics.append(f"{name}: {frequency:.1f}Hz")
            self.topic_stats[name] = 0

        if active_topics:
            self.get_logger().info("Freq | " + " | ".join(active_topics))
        else:
            self.get_logger().info("Waiting for data...")

        self.monitor_start = now


    # ========================================================
    # CALLBACKS
    # ========================================================

    def cb_att(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_attitude')
        euler = quat_to_euler(msg.q)
        self.latest_att = euler
        self.pub_att.publish(make_array(euler))

    def cb_rate(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_angular_velocity')
        p = float(msg.xyz[0])
        q = float(msg.xyz[1])
        r = float(msg.xyz[2])
        roll, pitch, _ = self.latest_att
        euler_rates = body_rate_to_euler_rate(p, q, r, roll, pitch)
        self.pub_att_rate.publish(make_array(euler_rates))

    def cb_pos(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_local_position')
        self.pub_pos.publish(make_array([float(msg.x), float(msg.y), float(msg.z)]))
        self.pub_vel.publish(make_array([float(msg.vx), float(msg.vy), float(msg.vz)]))
        self.pub_acc.publish(make_array([float(msg.ax), float(msg.ay), float(msg.az)]))
        # px4_t_s: PX4 clock (us since boot -> s; simulation time in SITL) | wall_t_s: host monotonic clock (s)
        self.pub_px4_time.publish(make_array([float(msg.timestamp) * 1e-6, time.monotonic()]))

    def cb_att_sp(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_attitude_setpoint')
        self.pub_att_sp.publish(make_array(quat_to_euler(msg.q_d)))
        self.pub_thrust_sp.publish(make_array([float(msg.thrust_body[0]), float(msg.thrust_body[1]), float(msg.thrust_body[2])]))

    def cb_att_rate_sp(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_rates_setpoint')
        self.pub_att_rate_sp.publish(make_array([float(msg.roll), float(msg.pitch), float(msg.yaw)]))
        
    def cb_trajectory_sp(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('trajectory_setpoint')
        
        # Tối ưu: Kiểm tra mảng an toàn để chống crash nếu PX4 gửi mảng rỗng
        sp_pos = [float(msg.position[0]), float(msg.position[1]), float(msg.position[2])] if len(msg.position) >= 3 else [0.0, 0.0, 0.0]
        sp_vel = [float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2])] if len(msg.velocity) >= 3 else [0.0, 0.0, 0.0]
        sp_acc = [float(msg.acceleration[0]), float(msg.acceleration[1]), float(msg.acceleration[2])] if len(msg.acceleration) >= 3 else [0.0, 0.0, 0.0]
        
        self.pub_pos_sp.publish(make_array(sp_pos))
        self.pub_vel_sp.publish(make_array(sp_vel))
        self.pub_acc_sp.publish(make_array(sp_acc))
        self.pub_yaw_sp.publish(make_array([float(msg.yaw)]))
        self.pub_yawspeed_sp.publish(make_array([float(msg.yawspeed)]))
        
    def cb_control_mode(self, msg):
        self.update_px4_timestamp(msg.timestamp)
        self.record_topic('vehicle_control_mode')
        
        out = Bool()
        out.data = bool(msg.flag_armed)
        self.pub_armed.publish(out)


    def cb_torque(self, msg):
        self.record_topic('torque_cmd')
        if len(msg.data) < 3: return
        values = msg.data[:3]
        if not valid_values(values): return
        timestamp = self.get_current_px4_timestamp()
        if timestamp is None: return

        out = VehicleTorqueSetpoint()
        out.timestamp = timestamp
        out.xyz = [float(values[0]), float(values[1]), float(values[2])]
        self.pub_torque.publish(out)


    def cb_thrust(self, msg):
        self.record_topic('thrust_cmd')
        if len(msg.data) < 3: return
        values = msg.data[:3]
        if not valid_values(values): return
        timestamp = self.get_current_px4_timestamp()
        if timestamp is None: return

        out = VehicleThrustSetpoint()
        out.timestamp = timestamp
        out.xyz = [float(values[0]), float(values[1]), float(values[2])]
        self.pub_thrust.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = Px4MatlabBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()