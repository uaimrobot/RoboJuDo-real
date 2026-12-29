"""G1 config for the table-tennis policy (PingPongPolicy): HITTER-style whole-body controller, 107 inputs -> 29 joint targets at 50 Hz.

Joint order, default pose and PD gains are the training's (pingpong/robot/actuators.py: holosoma's G1 motor model), NOT the stock G1
values of RoboJuDo: the env takes them from `action_dof` (Environment.update_dof_cfg), so the motors run kp, kd and torque limits the
policy was trained with. The checkpoint's run (params/training.yaml) sets the planner and the swing library.
"""

import numpy as np

from robojudo.config import ASSETS_DIR
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig
from robojudo.utils.pingpong_path import ensure_pingpong

ensure_pingpong()
from pingpong.robot import actuators as ha  # noqa: E402

# the policy's joint order (the swing library's / Isaac Lab's: breadth first, left and right interleaved)
POLICY_JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint", "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint",
    "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
_PERM = np.array([ha.JOINTS.index(j) for j in POLICY_JOINTS])


class PingPongDoF(DoFConfig):
    joint_names: list[str] = POLICY_JOINTS
    default_pos: list[float] | None = ha.DEFAULT[_PERM].tolist()
    stiffness: list[float] | None = ha.KP[_PERM].tolist()
    damping: list[float] | None = ha.KD[_PERM].tolist()
    torque_limits: list[float] | None = ha.TORQUE_LIMIT[_PERM].tolist()


# fix8-7 @16000: the real-robot pick since 2026-11-11 (robot 11-06 and 11-09: returned 24/25 of the balls it reached, fix6 73/100 in the
# same sessions). stage4-fix8-7, trained on the measured ball, paddle and friction; needs pingpong's targets_mixfix_aim_mixspin_mixe.npz.
# The previous pick, fix6-7 @16500, is pingpong_play/model_16500.pt (--checkpoint). Each is kept in RoboJuDo's assets with its params/
# (the player reads params/training.yaml next to it); where it came from: SOURCE.md there.
DEFAULT_CHECKPOINT = ASSETS_DIR / "motions" / "g1" / "pingpong_play_fix8" / "model_16000.pt"


class PingPongPolicyCfg(PolicyCfg):
    policy_type: str = "PingPongPolicy"
    robot: str = "g1"
    disable_autoload: bool = True  # the actor is loaded by PingPongPolicy (numpy), not as a torch.jit file

    freq: int = 50
    obs_dof: DoFConfig = PingPongDoF()
    action_dof: DoFConfig = PingPongDoF()

    checkpoint: str = str(DEFAULT_CHECKPOINT)
    """training checkpoint (<run>/model_N.pt): its run's params/training.yaml sets the planner and the swing library"""
    actor_path: str | None = None
    """load the actor from this .npz (pingpong.deploy.actor.Actor.export_npz) instead of the checkpoint: a computer without torch"""

    # --- what the mocap link delivers (the sim's OptiTrack preset) ---
    cam_hz: float = 240.0
    noise: float = 0.001  # m per axis: the estimator's gate and fit weights
    latency: float = 0.010  # s from capture to the estimator (schedules the first plan job)
    avoid_late: bool = False  # planner: a footwork step / stroke type that starts on time before a late swing (run_pingpong.py --avoid-late)
    planner_paddle_e: float | None = 0.65  # the paddle restitution the planner assumes (--planner-e); None: ball.yaml's. Between the drop test's
    # 0.74 and the robot's returns' 0.56 (2026-11-04): in simulation it holds up whichever of the two is real
    late_types: list[str] = []  # with avoid_late: for the balls late anyway, these stroke types first
    replane_max: float | None = None  # m: a late re-plan may move the committed strike plane + station forward / back by up to this
    # (--replane-max; 0 = off). None: the pingpong package's default (version-1: 0.10 = on since 2026-12-06; version-0 has no re-plane)
    inside_step_pref: float | None = None  # m: a plan whose sideways step toward the body (a forehand's to the left) is larger than this is
    # used only when no stroke type at any forward / back step needs less (--inside-step-pref; 0 = off). None: the pingpong package's
    # default (version-1: 0.3 = on since 2026-12-06; version-0 has no such option)
    far_bounce_restart: bool | None = None  # a ball that bounces on the thrower's half first (thrown like a serve) is started afresh from that
    # bounce, so its bounce on our half is the one planned for (--far-bounce-restart). None: the pingpong package's default (off; version-1
    # from 6ed8d68, 2026-12-22, has it). Off, such balls mostly get no plan (12-23 robot runs: 46 of 249 balls, the twin returned 4). On, in
    # MuJoCo (2026-12-22, model_31000, 256 serve-like balls): returned 1.2 -> 65 %, but the paddle touched the TABLE on 59 % of them (these
    # balls come through 7-13 cm lower after two bounces; 8 % on ordinary balls, unchanged by this setting). 2026-12-24 (RoboJuDo MuJoCo):
    # fix8 tripped the 40 deg pelvis-tilt stop twice in 158 serve-like balls with it on (model_31000: none in 256); ordinary balls identical
    skip_swings: list[str] = []  # swings the planner never chooses (--skip-swings): swing names (e.g. block_fh) or stroke type names (e.g.
    # forehand = all its tempos) of the checkpoint's library, on top of the checkpoint's own exclusions. [] = off. Re-plans keep the swing
    # already chosen. A name the library lacks is refused at start. Needs a pingpong package from 2026-12-24 (version-1 dda32ba). MuJoCo
    # (2026-12-24, model_31000, lab-like sensing, the 12-23 real normal throws): [block_fh, fh_drive_p35] returned 75.3 -> 81.6 %, the
    # paddle touching the table 2.5 -> 4.4 %; one of the two alone ~ +1-2 points; standard balls unchanged (91 %)
    last_resort_swings: list[str] = []  # stroke types the planner tries only when no other type can play the ball (--last-resort-swings):
    # stroke type names (e.g. forehand = all its tempos) of the checkpoint's library, after the checkpoint's own fallback types. [] = off.
    # Unlike skip_swings, those swings stay for the balls no other type can play. A swing name or a name the library lacks is refused at
    # start. Needs a pingpong package from 2026-12-29 (version-1 f5824a8). For model_31000 [forehand, fh_push_p5, fh_push_p9, fh_drive_p35]: MuJoCo
    # twin of the 15:26 + 16:11 robot runs (105 normal throws) returned 55 -> 66 (skip_swings [block_fh, fh_drive_p35]: 59), with
    # fitted_bounce + retime_max 6 73 -> 76; RoboJuDo MuJoCo, the 16:11 real throw paths: 67.8 -> 72.5 %, table contact 3.9 -> 3.1 %
    fitted_bounce: bool = False  # the planner's model of the incoming ball's bounce on our half fitted to the real balls (--fitted-bounce):
    # table restitution 0.92, friction 0.15, no effect of the spin on the flight after the bounce (the spin kept for the paddle hit).
    # False = off = the simulator's bounce. Needs a pingpong package from 2026-12-27 (version-1 c17d982). Fitted on the 12-23 robot runs (the
    # ball curved less after the bounce than planned). MuJoCo twin of those runs (live pipeline, normal throws): model_31000 returned
    # 52.4 -> 62.9 %, fix8 68.6 -> 74.5 %; RoboJuDo MuJoCo, whose ball bounces as the simulator: model_31000 standard / mixed-spin /
    # heavy-spin balls 93 / 81 / 70 -> 81 / 70 / 58 %
    retime_max: int = 0  # the running swing's strike time follows the re-plans (--retime-max): each re-plan moves it ONE step (20 ms)
    # toward the plan's, at most this many steps either way per swing. 0 = off = the strike time fixed once the clip runs. Needs a
    # pingpong package from 2026-12-28 (version-1 2bc7383). MuJoCo twin of the 15:26 + 16:11 robot runs (model_31000, live pipeline,
    # 105 normal throws): strike-time error left at the strike median 60 -> 0 ms; returned 55 -> 60 (10), with fitted_bounce 66 -> 73
    # (6), no falls
    swing_lead_ms: float = 0.0  # the swing's strike comes this many ms BEFORE the plan's (--swing-lead-ms), at the plan's racket
    # target, and the planner judges a swing on time with the same lead: for an arm that runs late. 0 = off; 0 .. 100. Needs a
    # pingpong package with the swing lead (version-1 e08a17d, 2026-12-29). 2026-12-29 robot_1: the joints put the paddle at its planned point
    # ~30 ms after the plan's strike time (F settings: 22 ms) vs 3-6 ms in MuJoCo; in a simulator, whose arm is on time, it makes the
    # swing early
    aim_correction: str | None = None  # the learned per-ball aim correction json for THIS checkpoint (--aim-correction; pingpong-relative,
    # e.g. data/aim_calib/aim_mlp_s5L_31000.json for s5_land model_31000). None: off. Fitted in MuJoCo only (version-1, 2026-12-08)
    aim_late: str | None = None  # the late aim correction json for THIS checkpoint (--aim-late; pingpong-relative, e.g.
    # data/aim_calib/aim_late_s5L_31000_250.json for s5_land model_31000): the aim correction decided again at the re-plans up to 250 ms
    # before the strike, with the better ball prediction and spin estimate. Needs aim_correction. None: off. Fitted in MuJoCo only
    # (version-1, 2026-12-09)
    aim_range: str = "inner"  # where the returns are aimed (--aim-range): "inner" = the inner 3 x 3 tiles of a 5 x 5 grid on the far half
    # (as trained, as before), "whole" = the whole far half (goals between the outer tile centres, the row next to the net included).
    # The aim corrections must be the ones fitted for that range (whole: data/aim_calib/aim_mlp_s5L_31000_wh.json +
    # aim_late_s5L_31000_wh_250.json): the pingpong runtime refuses a mismatch. Fitted in MuJoCo only (version-1, 2026-12-09)
    aim_plan: str | None = None  # the shot-by-shot aim (--aim-plan; pingpong/deploy/aim_plan.py, 2026-12-12): a 5 x 5 tile and / or the
    # ball speed off the racket per ball, cycled, e.g. "3,3", "2,2; 2,4; 4,2; 4,4", "3,3@5.0", "*@5.5" (ROW from the net 1-5, COL from
    # the robot's right 1-5, SPEED m/s). Tiles must lie in aim_range (inner: rows / columns 2-4). None: random aim (as before).
    # Tested in MuJoCo only
    compute_scale: float = 1.0  # x the measured planner time (1 = this computer is the one that will run it); sim only
    threaded: bool = False  # estimator + planner jobs on a worker thread: True on the robot, so a 20 ms job never holds up the 50 Hz loop
    pelvis_extrapolate: bool = True  # carry the (10-30 ms old) mocap pelvis pose forward to the present
    pelvis_stale_s: float = 0.05  # a pelvis pose older than this counts as lost (the launcher stops the robot after a while)
    # the rigid body perception tracks (run_pingpong.py --pose-body; 2026-12-11): "pelvis", or "torso" = a torso / head rigid body that
    # the table does not hide, turned into the pelvis pose with the waist angles of its capture time (pingpong/deploy/torso_pose.py).
    # Perception must stream the same body (natnet_relay.py --torso <name>) with its mount calibrated (torso_calibration.py)
    pose_body: str = "pelvis"
    torso_q_age: float = 0.0  # s: how much older the joint angles are than the step's time (torso_calibration.py measures it)
    pose_record: str | None = None  # a file: every torso frame with the waist angles (and the pelvis when seen): the calibration's input
    ball: str = "stickers"  # perception inside the player (g1_pingpong_inproc only): stickers | covered, as the sim world's ball_stickers
    seed: int = 0
    racket_z_offset: float = 0.0  # m added to the racket target's height in the OBSERVATION only (the arm sags below its target on the
    # robot: 4-6 cm in the 2026-11-02 shot log); the planner and the recorded targets keep the true height
    script_plans: str | None = None  # shadow swings: a shot log whose plans are replayed to the policy without a ball (run_pingpong.py
    # --script-plans; pingpong/deploy/script_plans.py)
    manual_port: int | None = None  # manual planner: swings typed in pingpong scripts/deploy/planner_console.py, UDP to this port
    # (run_pingpong.py --manual; pingpong/deploy/manual_plans.py)
    manual_host: str = "127.0.0.1"  # the interface it listens on (0.0.0.0: a console on another computer)
    record_shots: bool = False  # the runtime's shot recorder: ball samples, plans, paddle face per step (run_pingpong.py --log x.json)
