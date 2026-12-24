"""G1 environments for the table-tennis policy.

Sim: PingPongMujocoEnv on the ping-pong robot model (the paddle on the right wrist, the dummy left hand; assets/mjcf of the pingpong
package), with a SOLID table, the net and the analytic ball. The world frame is the table frame (home at the origin, the near table
edge 0.45 m ahead), so the born-place alignment is off. Real: the G1 over unitree_cpp, no odometry (the pelvis pose is OptiTrack's),
born-place alignment off (the IMU orientation and the encoders are used as they are).
"""

from typing import Literal

from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from robojudo.tools.tool_cfgs import ForwardKinematicCfg
from robojudo.utils.pingpong_path import ensure_pingpong

ensure_pingpong()
from pingpong import paths  # noqa: E402


class G1PingPongMujocoEnvCfg(G1MujocoEnvCfg):
    env_type: str = "PingPongMujocoEnv"
    xml: str = str(paths.MJCF_SCENE)
    forward_kinematic: ForwardKinematicCfg | None = None
    update_with_fk: bool = False
    visualize_extras: bool = False
    born_place_align: bool = False

    sim_dt: float = 0.0005  # 2000 Hz, as the pingpong evaluations
    sim_decimation: int = 40  # -> 50 Hz control
    headless: bool = True  # no viewer window
    solid_table: bool = True  # the table top, legs, net and posts collide with the robot
    paddle_extra_mass: float = 0.0  # kg added at the blade centre: the real paddle + connector are heavier than the model (sag test)
    # The joints' Coulomb friction (MuJoCo frictionloss): None keeps the model's 0.1 N m on every joint; a number s sets each joint the
    # real G1 was measured on (pingpong.robot.actuators.FRICTION_MEASURED, its sticking torque) to s x that value, the rest unchanged
    joint_friction_share: float | None = None
    # Speed-dependent (viscous) joint friction, MuJoCo joint damping: None keeps the model's 0; a number s gives every waist and arm joint
    # (shoulders, elbows, wrists) a drag of s x its own kd per rad/s, the same as running that joint's kd at (1 + s) x. Legs unchanged
    joint_damping_share: float | None = None
    # s: every commanded target reaches the motors this late (the real loop's state read + policy + command), applied per physics step;
    # the motors' PD law keeps running at the physics rate on the delayed target. 0: none
    action_delay: float = 0.0
    # {joint name: rad}: a joint sensor that reads wrong, as the TRUE angle minus what the sensor reads (the paddle check's fitted
    # offset, e.g. right_shoulder_roll_joint -0.12). The motors' PD and the policy both see the reading, as on the robot. None: exact
    joint_reading_error: dict | None = None
    # {joint name: rad} added to that joint's sensor reading, and taken off the target sent to its motor: a joint whose sensor reads
    # wrong by a known amount (the TRUE angle minus the reading, as the paddle / pose check measures it; 2026-12-24: right shoulder roll
    # about -7 deg). The policy then sees and commands true angles. None: the readings as they are
    joint_zero_correction: dict | None = None


class G1PingPongUnitreeCfg(G1UnitreeCfg):
    enable_odometry: bool = False


class G1PingPongRealEnvCfg(G1RealEnvCfg):
    unitree: G1PingPongUnitreeCfg = G1PingPongUnitreeCfg(net_if="eth0")
    odometry_type: Literal["NONE", "DUMMY", "UNITREE", "ZED"] = "NONE"
    forward_kinematic: ForwardKinematicCfg | None = None
    update_with_fk: bool = False
    born_place_align: bool = False
    # {joint name: rad} added to that joint's sensor reading, and taken off the target sent to its motor: a joint whose sensor reads
    # wrong by a known amount (the TRUE angle minus the reading, as the paddle / pose check measures it; 2026-12-24: right shoulder roll
    # about -7 deg). The policy then sees and commands true angles. None: the readings as they are
    joint_zero_correction: dict | None = None
