"""The game's real-world noise (`-c g1_pingpong_game`, scripts/pingpong_game.py): what differs between the clean simulator and the lab.

Each setting has a value and, where it makes sense, a random part "±" (one standard deviation, at most 2.5 of them): a new number is drawn
for every throw. The policy, the planner and the estimator are not told: they keep the settings of the command line, as on the robot.

    --noise real                          a preset: off, standard (the game as it was: the lab's dots and dropouts), real, hard
    --noise real paddle_e=0.7:0.05        ... with one setting changed: KEY=VALUE or KEY=VALUE:SPREAD (the page changes them live)

Where the `real` preset's numbers come from: each setting's tip below (the lab, 2026-11-04 .. 12-29); what no tip
gives a lab number for is a guess. One is fitted: motor_delay 35 ms stands for the lateness of the real arm in full swings, whose cause is unknown (in small
steps the motors are at most 10 ms late). With it, 92 of the robot's real throws end about as on the robot on 12-29 (docs/g1_pingpong_deployment.md A5).
Everything here acts on the simulated world only (MuJoCo's model, the simulated cameras, the readings handed to the policy).
"""

import math
import zlib
from collections import deque

import numpy as np

# key: (group, label, unit, lowest, highest, step, largest spread (0: no random part), tip)
PARAMS = {
    "table_e": ("Ball and table", "Table bounce", "", 0.7, 1.0, 0.005, 0.1, "Restitution. Measured 0.945; real bounces fit 0.92 to 0.98"),
    "table_mu": ("Ball and table", "Table friction", "", 0.0, 0.8, 0.01, 0.2, "0.25 in the literature; the real balls of 12-23 fit 0.15"),
    "air_drag": ("Ball and table", "Air drag", "x", 0.0, 2.0, 0.01, 0.3, "Times the measured drag (its error: 3 %)"),
    "spin_curve": ("Ball and table", "Curve from spin", "x", 0.0, 2.0, 0.05, 0.5, "Times the model's Magnus force; never measured"),
    "paddle_e": ("Paddle", "Paddle bounce", "", 0.3, 1.0, 0.01, 0.15, "Restitution. Measured 0.74 ± 0.025 (drop test)"),
    "paddle_mu": ("Paddle", "Paddle friction", "", 0.0, 1.5, 0.01, 0.3, "0.6 is a guess (pips-out rubber)"),
    "paddle_twist": ("Paddle", "Mount: twisted", "°", -15, 15, 0.5, 8, "Turned about its handle: the face more open or closed. The robot does not know"),
    "paddle_bend": ("Paddle", "Mount: bent", "°", -15, 15, 0.5, 8, "Bent at the wrist, across the face. The robot does not know"),
    "paddle_shift": ("Paddle", "Mount: further out", "mm", -30, 30, 1, 15, "Along the handle. The robot does not know"),
    "paddle_mass": ("Paddle", "Extra weight", "g", 0, 300, 5, 50, "At the blade's centre. The real paddle weighs what the model's does"),
    "ball_jitter": ("Ball tracking", "Jitter", "mm", 0, 20, 0.5, 0, "Each dot on the ball, every frame, each axis. Lab: about 5.5"),
    "scatter_p": ("Ball tracking", "Scatter: how often", "%", 0, 60, 1, 0, "Frames in which the whole ball is seen in a wrong place"),
    "scatter_mm": ("Ball tracking", "Scatter: how far", "mm", 0, 200, 5, 0, "0.5 to 1.5 times this. Lab: 14 to 20 % of frames were over 25 mm off on 12-29"),
    "blink_rate": ("Ball tracking", "Disappears", "/s", 0, 20, 0.5, 0, "How often the ball is lost. Lab, 12-29: 2.7 times a second for 25 ms or longer"),
    "blink_ms": ("Ball tracking", "Gone for", "ms", 0, 300, 5, 0, "On average. Lab: half of the long ones 33 ms, one in ten 70 ms"),
    "dots_lost": ("Ball tracking", "Dots missed", "%", 0, 80, 1, 0, "Each dot on the ball, every frame"),
    "far_lost": ("Ball tracking", "Dots missed far away", "%", 0, 80, 1, 0, "On top, over your half of the table (few cameras there)"),
    "cam_delay": ("Camera data", "Delay", "ms", 0, 150, 1, 40, "From the picture to the robot. Lab: 14"),
    "cam_jitter": ("Camera data", "Uneven delay", "ms", 0, 60, 1, 0, "Extra, per frame, on average. Lab: one frame in twenty came 35 ms late or more"),
    "lag_rate": ("Camera data", "Lag spikes", "/s", 0, 5, 0.1, 0, "Nothing arrives for a while, then everything at once"),
    "lag_ms": ("Camera data", "Spike length", "ms", 0, 300, 5, 0, "0.5 to 1.5 times this. Lab: up to 109 ms seen on 12-22"),
    "pose_noise": ("Camera data", "Robot position noise", "mm", 0, 20, 0.5, 0, "Of the torso's tracked pose. Lab: 0.25"),
    "heading": ("Camera data", "Robot heading error", "°", -15, 15, 0.5, 8, "The tracked torso is turned against the real one"),
    "joint_friction": ("Robot", "Joint friction", "x", 0, 2, 0.05, 0.5, "Times what was measured on the real G1; 0 = the plain model's"),
    "joint_damping": ("Robot", "Speed friction, arms", "x", 0, 2, 0.05, 0.3, "Times each arm and waist joint's own damping gain"),
    "motor_delay": ("Robot", "Motor delay", "ms", 0, 150, 1, 20, "Every command reaches the motors this late. In small steps the real motors are at most 10 late; the preset has 35 because the real arm is that late in full swings, nobody knows why"),
    "motor_strength": ("Robot", "Motor strength", "x", 0.5, 1.3, 0.01, 0.2, "± is another number for every joint. Lab: 0.97 to 1.01"),
    "joint_zero": ("Robot", "Joint zero error", "°", 0, 8, 0.1, 0, "Every joint's sensor reads wrong by a random amount of this size, on top of --joint-reading-error"),
    "joint_noise": ("Robot", "Joint angle noise", "°", 0, 3, 0.05, 0, "Lab: 0.04"),
    "speed_noise": ("Robot", "Joint speed noise", "rad/s", 0, 2, 0.05, 0, "Never measured; the policy was trained with 0.29"),
    "sense_delay": ("Robot", "Body sensor delay", "ms", 0, 40, 1, 10, "Joint angles and balance sensor, as the policy gets them. Lab: about 8"),
    "imu_tilt": ("Robot", "Balance sensor error", "°", 0, 8, 0.1, 0, "A fixed tilt in a random direction. Lab: 0.8"),
    "plan_delay": ("Robot's computer", "Planner takes longer", "ms", 0, 150, 1, 30, "Added to every plan's computing time. Lab: half of them 8 ms, one in ten 31 ms"),
    "freeze_p": ("Robot's computer", "Freezes: how often", "%", 0, 100, 1, 0, "Of the throws: once in the ball's flight the whole program stops"),
    "freeze_ms": ("Robot's computer", "Freeze length", "ms", 0, 500, 10, 0, "The motors hold the last command. Lab: 347 ms, once in 165 s"),
}
OFF = {**{k: (0.0, 0.0) for k in PARAMS}, "table_e": (0.945, 0), "table_mu": (0.25, 0), "air_drag": (1, 0), "spin_curve": (1, 0), "paddle_e": (0.74, 0),
       "paddle_mu": (0.6, 0), "motor_strength": (1, 0)}
REAL = {"table_e": (0.94, 0.015), "table_mu": (0.15, 0.04), "air_drag": (1, 0.03), "paddle_e": (0.74, 0.025), "paddle_mu": (0.6, 0.1),
        "paddle_twist": (0, 2), "paddle_bend": (0, 2), "paddle_shift": (0, 3), "ball_jitter": (6, 0), "scatter_p": (14, 0), "scatter_mm": (35, 0),
        "blink_rate": (4, 0), "blink_ms": (35, 0), "dots_lost": (15, 0), "far_lost": (12, 0), "cam_delay": (14, 3), "cam_jitter": (5, 0),
        "lag_rate": (0.3, 0), "lag_ms": (60, 0), "pose_noise": (0.5, 0), "heading": (0, 1), "joint_friction": (1, 0.1), "motor_delay": (35, 8),
        "motor_strength": (0.99, 0.02), "joint_zero": (1, 0), "joint_noise": (0.05, 0), "speed_noise": (0.1, 0), "sense_delay": (8, 2),
        "imu_tilt": (0.8, 0), "plan_delay": (8, 6), "freeze_p": (1, 0), "freeze_ms": (300, 0)}
HARD = {**REAL, "table_e": (0.93, 0.025), "paddle_e": (0.73, 0.04), "paddle_mu": (0.6, 0.15), "paddle_twist": (0, 3), "paddle_bend": (0, 3), "paddle_shift": (0, 5),
        "ball_jitter": (7.5, 0), "scatter_p": (20, 0), "scatter_mm": (45, 0), "blink_rate": (6, 0), "blink_ms": (45, 0), "dots_lost": (20, 0), "cam_delay": (18, 4),
        "cam_jitter": (7, 0), "lag_rate": (0.5, 0), "lag_ms": (80, 0), "heading": (0, 1.5), "motor_delay": (38, 8), "motor_strength": (0.97, 0.03),
        "joint_zero": (1.3, 0), "speed_noise": (0.2, 0), "sense_delay": (10, 3), "imu_tilt": (1, 0), "plan_delay": (14, 8), "freeze_p": (3, 0)}
SPREAD_MAX = 2.5  # a draw is at most this many spreads from the value


def parse(words):
    """--noise's words -> (preset name or None, {key: (value, spread or None)}); ValueError with a readable reason."""
    preset, over = None, {}
    for w in words or ():
        k, eq, v = w.partition("=")
        if not eq:
            if k not in ("off", "standard", "real", "hard"):
                raise ValueError(f"{w!r} is not off, standard, real, hard or KEY=VALUE[:SPREAD]")
            preset = k
            continue
        try:
            nums = [float(x) for x in v.split(":")]
        except ValueError:
            nums = []
        if len(nums) not in (1, 2):
            raise ValueError(f"{w!r}: KEY=VALUE or KEY=VALUE:SPREAD, numbers")
        over[k] = (nums[0], nums[1] if len(nums) == 2 else None)
    check(over)
    return preset, over


def check(d):
    """{key: (value, spread or None)} inside PARAMS' limits, or ValueError."""
    for k, vs in d.items():
        if k not in PARAMS:
            raise ValueError(f"no setting {k!r}; have {', '.join(PARAMS)}")
        _, label, _, lo, hi, _, smax, _ = PARAMS[k]
        if not isinstance(vs, (list, tuple)) or len(vs) != 2 or not all(x is None or (isinstance(x, (int, float)) and math.isfinite(x)) for x in vs) or vs[0] is None:
            raise ValueError(f"{k}: [value, spread]")
        if not lo <= vs[0] <= hi:
            raise ValueError(f"{k} ({label}): {lo:g} to {hi:g}")
        if vs[1] and not 0 <= vs[1] <= smax:
            raise ValueError(f"{k} ({label}): " + (f"a spread of 0 to {smax:g}" if smax else "has no spread"))


class Noise:
    """The settings, and the hooks that act on one simulation (pipe: the RlPipeline, world: its PingPongSimWorldCtrl)."""

    def __init__(self, pipe, world, words=()):
        self.policy = pipe._inner_policy()
        self.env, self.rt, self.world, self.emu = pipe.env, self.policy.rt, world, world.emu
        env, emu, m = self.env, self.emu, self.env.model
        from pingpong.robot.actuators import FRICTION_MEASURED, JOINTS, KD

        cfg = env.cfg_env
        self.presets = {"off": dict(OFF), "standard": {**OFF, "ball_jitter": (1000 * emu.ball_noise, 0), "dots_lost": (100 * emu.sticker_drop, 0),
                        "far_lost": (100 * emu.far_drop, 0), "cam_delay": (1000 * emu.latency, 0), "pose_noise": (1000 * emu.pelvis_noise, 0),
                        "joint_friction": (cfg.joint_friction_share or 0, 0), "joint_damping": (cfg.joint_damping_share or 0, 0),
                        "motor_delay": (1000 * cfg.action_delay, 0)}, "real": {**OFF, **REAL}, "hard": {**OFF, **HARD}}
        # (standard = the world as the config and the flags built it; the page's sliders must reach it)
        self.presets = {n: {k: (float(v), float(s)) for k, (v, s) in p.items()} for n, p in self.presets.items()}
        # what the model came with
        self.link, self.face = m.body("right_paddle_link").id, m.body("right_paddle_face").id
        self.pos0, self.quat0, self.mass0 = m.body_pos[self.link].copy(), m.body_quat[self.link].copy(), float(m.body_mass[self.face])
        self.fric0, self.damp0 = m.dof_frictionloss.copy(), m.dof_damping.copy()
        dof = {m.joint(j).name: int(m.jnt_dofadr[j]) for j in range(m.njnt)}
        self.measured = np.zeros(m.nv)
        for n, v in FRICTION_MEASURED.items():
            self.measured[dof[n]] = v
        self.upper_kd = np.zeros(m.nv)
        for n, v in zip(JOINTS, KD):
            if n.startswith("waist_") or any(s in n for s in ("shoulder", "elbow", "wrist")):
                self.upper_kd[dof[n]] = v
        self.kp, self.kd = np.array(env.stiffness, float), np.array(env.damping, float)
        self.read0 = None if env._read_err is None else env._read_err.copy()
        b = env.ball
        self.k_drag, self.k_magnus = float(b.k_drag[0]), float(b.k_magnus[0])
        self.streams, self._poll = {}, emu.poll
        self.held, self.last_release, self.lag_until, self.blink_until, self.freeze_at = deque(), -math.inf, -math.inf, -math.inf, None
        self.frozen_until, self.past = -math.inf, deque(maxlen=4)
        self.values, self.drawn, self.seen = dict(self.presets["standard"]), {}, []
        self.draw(0)
        self.launch(0.0)
        self._hook()
        preset, over = parse(words)
        self.set(over, preset or "standard")

    # ---- settings
    def set(self, over=None, preset=None):
        """Change settings (checked first); they act from the next draw on."""
        over = dict(over or {})
        check(over)
        if preset is not None:
            if preset not in self.presets:
                raise ValueError(f"no preset {preset!r}")
            self.values = dict(self.presets[preset])
        for k, (v, s) in over.items():
            self.values[k] = (float(v), self.values[k][1] if s is None else float(s))

    @property
    def preset(self):
        return next((n for n, p in self.presets.items() if p == self.values), None)

    def command(self):
        """The --noise words that give these settings."""
        base = self.preset or min(self.presets, key=lambda n: sum(self.presets[n][k] != v for k, v in self.values.items()))
        return " ".join([base] + [f"{k}={v:g}" + (f":{s:g}" if PARAMS[k][6] else "") for k, (v, s) in self.values.items() if self.presets[base][k] != (v, s)])

    def describe(self):
        """For the page (model.json)."""
        keys = ("group", "label", "unit", "min", "max", "step", "spread_max", "tip")
        return dict(params=[dict(key=k, **dict(zip(keys, p))) for k, p in PARAMS.items()], presets=self.presets)

    # ---- one throw's numbers
    def draw(self, seed):
        """New random numbers for the next throw, from this seed, and the world set to them. The same seed with other settings: the same
        luck (each setting has its own random stream)."""
        self.seed, self.stroke = int(seed), 0
        env, m, v = self.env, self.env.model, {}
        for k, (val, sd) in self.values.items():
            lo, hi = PARAMS[k][3:5]
            z = float(np.clip(self._rng(k).normal(), -SPREAD_MAX, SPREAD_MAX))
            v[k] = float(np.clip(val + sd * z, lo, hi)) if k != "motor_strength" else val  # (each joint's own, below)
        self.v = v
        self.drawn = {k: round(v[k], 4) for k, (_, sd) in self.values.items() if sd and k != "motor_strength"}
        b = env.ball
        b.table_e[:], b.table_mu[:], b.paddle_e[:], b.paddle_mu[:] = v["table_e"], v["table_mu"], v["paddle_e"], v["paddle_mu"]
        b.k_drag[:], b.k_magnus[:] = self.k_drag * v["air_drag"], self.k_magnus * v["spin_curve"]
        # the paddle in its mount (MuJoCo's body: the ball, the table contact and the picture all follow; the robot's own model does not)
        tw, be = math.radians(v["paddle_twist"]) / 2, math.radians(v["paddle_bend"]) / 2
        q = _qmul(_qmul(self.quat0, (math.cos(be), 0, 0, math.sin(be))), (math.cos(tw), math.sin(tw), 0, 0))
        m.body_quat[self.link] = q / np.linalg.norm(q)
        m.body_pos[self.link] = self.pos0 + _rotate(self.quat0, (v["paddle_shift"] / 1000, 0, 0))
        m.body_mass[self.face] = self.mass0 + v["paddle_mass"] / 1000
        # the joints
        std = self.presets["standard"]
        fr, da = v["joint_friction"], v["joint_damping"]
        m.dof_frictionloss[:] = self.fric0 if fr == std["joint_friction"][0] else np.where(self.measured > 0, np.maximum(0.1, fr * self.measured), self.fric0)
        m.dof_damping[:] = self.damp0 + (da - std["joint_damping"][0]) * self.upper_kd
        n = env.num_dofs
        val, sd = self.values["motor_strength"]
        k = np.clip(val + sd * np.clip(self._rng("motor_strength").normal(size=n), -SPREAD_MAX, SPREAD_MAX), 0.3, 1.5)
        env.set_gains(self.kp * k, self.kd * k)
        zero = math.radians(v["joint_zero"]) * np.clip(self._rng("joint_zero_each").normal(size=n), -SPREAD_MAX, SPREAD_MAX)
        env._read_err = self.read0 if not v["joint_zero"] else ((0 if self.read0 is None else self.read0) + zero).astype(np.float32)
        self._motor_delay(int(round(v["motor_delay"] / 1000 / env.sim_dt)))
        # the balance sensor's tilt
        a = self._rng("imu_dir").uniform(0, 2 * math.pi)
        t = math.radians(v["imu_tilt"]) / 2
        self.imu_q = (math.cos(t), math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), 0.0)
        # the cameras
        e = self.emu
        e.ball_noise, e.sticker_drop, e.far_drop = v["ball_jitter"] / 1000, v["dots_lost"] / 100, v["far_lost"] / 100
        e.latency, e.pelvis_noise = v["cam_delay"] / 1000, v["pose_noise"] / 1000
        h = math.radians(v["heading"])
        self.turned = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1.0]])

    def _rng(self, what):
        return np.random.default_rng([self.seed, zlib.crc32(what.encode())] + ([self.stroke] if self.stroke else []))

    def _motor_delay(self, steps):
        env, q = self.env, self.env._target_queue
        if q is not None and steps and len(q):  # the commands on their way stay on their way
            while len(q) < steps:
                q.appendleft(q[0])
            while len(q) > steps:
                q.popleft()
        elif not steps:
            env._target_queue = None
        env.action_delay_steps = steps

    def launch(self, t, stroke=0):
        """The ball leaves now: the frame-by-frame noise starts from the throw's seed (and, in a rally, the stroke's number)."""
        self.stroke = stroke if stroke > 1 else 0
        self._pictures_until(t)
        self.streams = {}
        self.emu.rng = self._rng("cameras")
        self.emu.phase, self.emu.n_next = t + self._rng("beat").uniform(0, 1.0 / self.emu.hz), 0  # (the cameras' beat is part of the luck)
        r = self._rng("freeze")
        hit, at = r.random() < self.v["freeze_p"] / 100, r.uniform(0.1, 0.9)
        self.freeze_at = t + at if hit and self.v["freeze_ms"] > 0 else None
        self.froze = False

    def _pictures_until(self, t):
        """The pictures taken up to t go on their way now."""
        e = self.emu
        lat, e.latency = e.latency, 0.0
        for f in self._poll(t, hide_ball=True):
            f.t_arrival += lat
            self._send(f)
        e.latency = lat

    def _send(self, f):
        """A picture on its way: when it will reach the robot."""
        v, r = self.v, self.stream("arrival")
        late, lag, size = r.exponential(), r.random(), r.uniform(0.5, 1.5)
        at = max(f.t_arrival + late * v["cam_jitter"] / 1000, self.frozen_until)
        if at > self.lag_until and v["lag_ms"] > 0 and lag < v["lag_rate"] / self.emu.hz:
            self.lag_until = at + size * v["lag_ms"] / 1000
        f.t_arrival = self.last_release = max(at, self.lag_until, self.last_release)
        self.held.append(f)

    def flush(self):
        """The robot was put back: nothing old is on its way any more."""
        self.held.clear()
        self.past.clear()
        self.seen.clear()
        self.last_release = self.lag_until = self.blink_until = self.frozen_until = -math.inf
        self.freeze_at = None

    @property
    def mount(self):
        m = self.env.model
        return dict(body=int(self.link), pos=m.body_pos[self.link].round(6).tolist(), quat=m.body_quat[self.link].round(7).tolist())

    def stream(self, k):
        if k not in self.streams:
            self.streams[k] = self._rng("stream " + k)
        return self.streams[k]

    # ---- the hooks
    def _hook(self):
        emu, rt = self.emu, self.rt
        stickers, on_msg, job, see = emu._sticker_markers, rt.on_perception, rt.pipe._job, self.policy.get_observation
        add_pelvis, add_torso, step = emu.add_pelvis, emu.add_torso, self.env.step

        def sticker_markers(pb, tf):
            p = stickers(pb, tf)
            v, r = self.v, self.stream("ball")
            new, off, d, far, gone = r.random(), r.random(), r.normal(size=3), r.uniform(0.5, 1.5), r.exponential()  # (always drawn: the same luck)
            if tf < self.blink_until:
                return p[:0]
            if v["blink_ms"] > 0 and new < v["blink_rate"] / emu.hz:
                self.blink_until = tf + gone * v["blink_ms"] / 1000
                return p[:0]
            if off < v["scatter_p"] / 100:
                p = p + d / np.linalg.norm(d) * far * v["scatter_mm"] / 1000
            return p

        def poll_late(now, hide_ball=False):
            for f in self._poll(now, hide_ball=hide_ball):
                self._send(f)
            out = []
            while now >= self.frozen_until - 1e-9 and self.held and self.held[0].t_arrival <= now + 1e-12:
                out.append(self.held.popleft())
            return out

        def on_perception(m):
            if m.ball is not None:
                self.seen.append([round(float(m.t), 4)] + [round(float(x), 4) for x in m.ball])
            on_msg(m)

        def env_step(target, *a, **k):
            self.last_target = np.array(target)
            step(target, *a, **k)

        emu.add_pelvis = lambda t, p, R: add_pelvis(t, p, R @ self.turned)
        emu.add_torso = lambda t, p, R: add_torso(t, p, R @ self.turned)
        self.env.step = env_step

        def slow_job(S, T):
            out = job(S, T)
            if out is not None and self.v["plan_delay"]:
                out["compute"] += self.v["plan_delay"] / 1000 * self.stream("plan").uniform(0.5, 1.5)
            return out

        def get_observation(env_data, ctrl_data):
            return see(self._feel(env_data), ctrl_data)

        emu._sticker_markers, emu.poll, rt.on_perception, rt.pipe._job = sticker_markers, poll_late, on_perception, slow_job
        self.policy.get_observation = get_observation

    def _feel(self, d):
        """The robot's own sensors as the policy gets them: late, noisy, tilted."""
        v = self.v
        now = [np.asarray(d.dof_pos, float), np.asarray(d.dof_vel, float), np.asarray(d.base_quat, float), np.asarray(d.base_ang_vel, float)]
        self.past.append(now)
        if not (v["sense_delay"] or v["joint_noise"] or v["speed_noise"] or v["imu_tilt"]):
            return d
        s = v["sense_delay"] / 1000 / self.env.control_dt  # in control steps back, between the two readings around it
        i = min(int(s), len(self.past) - 1)
        a, b, w = self.past[-1 - i], self.past[-min(i + 2, len(self.past))], s - int(s)
        if np.dot(a[2], b[2]) < 0:
            b = [b[0], b[1], -b[2], b[3]]
        pos, vel, quat, gyro = ((1 - w) * x + w * y for x, y in zip(a, b))
        r = self.stream("joints")
        d = d.copy()
        d.dof_pos = (pos + r.normal(size=len(pos)) * math.radians(v["joint_noise"])).astype(np.float32)
        d.dof_vel = (vel + r.normal(size=len(vel)) * v["speed_noise"]).astype(np.float32)
        x, y, z, w_ = quat / np.linalg.norm(quat)
        q = _qmul((w_, x, y, z), self.imu_q)
        d.base_quat = np.array([q[1], q[2], q[3], q[0]], np.float32)
        d.base_ang_vel = gyro.astype(np.float32)
        return d

    def frozen(self, t):
        """Has the robot's program stopped at t? Then this call was the step: the physics went on, with the last command."""
        if self.freeze_at is not None and t >= self.freeze_at:
            self.frozen_until, self.freeze_at, self.froze = t + self.v["freeze_ms"] / 1000, None, True
        if t < self.frozen_until - 1e-9:
            self.world.get_data()  # (the cameras go on; what they send waits in `held`)
            self.env.step(self.last_target)
            return True
        if self.frozen_until > 0:  # it runs again: the planner's next job starts now, not back then
            self.frozen_until = -math.inf
            sh = self.rt.pipe.shot
            if sh is not None:
                sh["next_T"] = max(sh["next_T"], t)
        return False


def _qmul(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def _rotate(q, v):
    q = np.asarray(q, float)
    return _qmul(_qmul(q, (0.0, *v)), q * (1, -1, -1, -1))[1:]
