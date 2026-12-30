"""The browser game behind `scripts/run_pingpong.py -c g1_pingpong_game`: you throw the balls, first person, and see how the robot reacts.

    python scripts/run_pingpong.py -c g1_pingpong_game --pose-body torso --checkpoint ... --log      # the real robot's command, another config
    -> open http://localhost:8770 (VS Code forwards the port)

run_pingpong.py builds the pipeline from the config and the flags, as for the robot; this module steps it at real time, serves the page
(pingpong_game_web/) and plays the opponent: the world's cameras see the browser's balls instead of a scenario's. Every throw is saved
(logs/pingpong-game/*.jsonl) with its start state, the noise settings and the command's flags. Simulation only. It listens on this computer only
(--game-host 0.0.0.0 opens it to the network: there is no login).
"""

import base64
import json
import math
import os
import queue
import random
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pingpong_game_command as command

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEB = HERE / "pingpong_game_web"


def use_game_root():
    """Before robojudo loads: PINGPONG_ROOT for the game. It needs the simulator (pingpong-version-1) AND the planner / deploy code the
    robot runs (humanoid-pingpong); no folder has both, so they are put together as links in ~/.cache/robojudo_pingpong_game. A PINGPONG_ROOT
    that is set stays the robot's side; one that has the simulator too is used as it is."""
    pp = REPO.parent.parent / "playground" / "humanoid_pingpong"
    sim, given = pp / "pingpong-version-1", os.environ.get("PINGPONG_ROOT")
    robot = Path(given).expanduser().resolve() if given else pp / "humanoid-pingpong"
    command.given_root, command.roots = given, [robot, sim]
    if (robot / "pingpong" / "sim2sim").is_dir():
        command.roots = [robot]
        return robot
    for r in (sim, robot):
        if not (r / "pingpong" / "__init__.py").exists():
            raise SystemExit(f"g1_pingpong_game needs the pingpong package {r}: not found")
    dest = Path.home() / ".cache" / "robojudo_pingpong_game"

    def link(path, target):
        for d in reversed(path.relative_to(dest).parents):  # never write through a link into one of the packages
            if (dest / d).is_symlink():
                (dest / d).unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            if os.readlink(path) == str(target):
                return
            path.unlink()
        path.symlink_to(target)

    merged = (Path("pingpong/planner"), Path("pingpong/deploy"), Path("data/aim_calib"))  # folders with files of both, the robot's winning

    def walk(rel):
        for e in (sim / rel).iterdir():
            r = rel / e.name
            if e.name in ("__pycache__", ".git") or r in merged:
                continue
            if any(r in m.parents for m in merged):
                walk(r)
            else:
                link(dest / r, e)

    walk(Path("."))
    for rel in merged:
        for src in (sim, robot):
            for e in (src / rel).iterdir() if (src / rel).is_dir() else ():
                if e.name != "__pycache__" and not (src is sim and (robot / rel / e.name).exists()):
                    link(dest / rel / e.name, e)
    os.environ["PINGPONG_ROOT"] = str(dest)
    return robot


def model_json(m, cell=0.005):
    """What the browser draws: bodies, joints, the visual shapes; meshes thinned to a `cell` m vertex grid (462k -> ~100k faces)."""
    import mujoco
    import numpy as np

    b64 = lambda a: base64.b64encode(a.tobytes()).decode()  # noqa: E731
    bodies = [dict(name=m.body(b).name, parent=int(m.body_parentid[b]), pos=m.body_pos[b].round(6).tolist(), quat=m.body_quat[b].round(7).tolist(),
                   joints=list(range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))) for b in range(m.nbody)]
    joints = [dict(type=int(m.jnt_type[j]), adr=int(m.jnt_qposadr[j]), axis=m.jnt_axis[j].round(7).tolist(),
                   pos=m.jnt_pos[j].round(6).tolist()) for j in range(m.njnt)]
    geoms, meshes = [], {}
    for g in range(m.ngeom):
        t = int(m.geom_type[g])
        if m.geom_group[g] == 3 or t == mujoco.mjtGeom.mjGEOM_PLANE:  # collision shapes, the floor
            continue
        G = dict(name=m.geom(g).name, body=int(m.geom_bodyid[g]), type=t, size=m.geom_size[g].round(6).tolist(),
                 pos=m.geom_pos[g].round(6).tolist(), quat=m.geom_quat[g].round(7).tolist(), rgba=m.geom_rgba[g].round(3).tolist())
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            k = G["mesh"] = int(m.geom_dataid[g])
            if k not in meshes:
                va, fa = m.mesh_vertadr[k], m.mesh_faceadr[k]
                V = m.mesh_vert[va:va + m.mesh_vertnum[k]]
                F = m.mesh_face[fa:fa + m.mesh_facenum[k]]
                n = np.zeros_like(V)  # the two sides of a thin shell stay apart: grid cell + the way the surface faces
                fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
                for c in range(3):
                    np.add.at(n, F[:, c], fn)
                ax = np.abs(n).argmax(1)
                side = 2 * ax + (n[np.arange(len(n)), ax] > 0)
                key = np.column_stack([np.round(V / cell).astype(int), side])
                _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
                F = inv.reshape(-1)[F]
                assert len(first) < 65536  # (16-bit indices)
                F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
                meshes[k] = dict(v=b64(V[first].astype("<f4")), f=b64(F.astype("<u2")))
        geoms.append(G)
    return dict(nq=int(m.nq), qpos0=m.qpos0.round(7).tolist(), bodies=bodies, joints=joints, geoms=geoms, meshes=meshes)


LIMITS = dict(p=((1.85, 5.0), (-2.0, 2.0), (0.4, 2.6)), speed=12.0, spin=200.0)  # what a throw may be


def check_throw(d):
    """The browser's {p, v, w} as three lists of 3 floats, or ValueError."""
    out = []
    for k in ("p", "v", "w"):
        x = d.get(k)
        if not isinstance(x, list) or len(x) != 3 or not all(isinstance(a, (int, float)) and math.isfinite(a) for a in x):
            raise ValueError(f"{k}: three numbers")
        out.append([float(a) for a in x])
    if not all(lo <= a <= hi for a, (lo, hi) in zip(out[0], LIMITS["p"])):
        raise ValueError("p: outside the player's area")
    if math.hypot(*out[1]) > LIMITS["speed"] or math.hypot(*out[2]) > LIMITS["spin"]:
        raise ValueError("too fast")
    return out


class Game:
    """The simulation, stepped by one thread (run()); the web threads only put commands in and take messages out."""

    def __init__(self, pipe, cfg, args, max_tilt_deg=40.0, start_offset=(0.0, 0.0, 0.0), noise=(), parser=None):
        import numpy as np
        from pingpong_noise import Noise

        self.np, self.pipe, self.parser = np, pipe, parser
        self.boot = f"{time.time():.3f}"  # this start of the program: an open page loads itself again after another one
        self.env, self.rt = pipe.env, pipe._inner_policy().rt
        self.world = next(c.inst for c in pipe.ctrl_manager.controllers.values() if c.inst.__class__.__name__ == "PingPongSimWorldCtrl")
        self.world.k = 1  # with n_shots = 1: the world serves nothing by itself; a throw makes room for one ball (_launch)
        self.world.cfg_ctrl.n_shots = 1
        self.cos_tilt, self.start = math.cos(math.radians(max_tilt_deg)), start_offset
        self.settings = dict(args=list(args), checkpoint=str(cfg.policy.checkpoint))
        self.old_shots = []  # the runtime's records from before the robot's resets (a reset empties rt.shots)
        self.dt = 1.0 / cfg.policy.freq
        self.model = model_json(self.env.model)
        self.noise = Noise(pipe, self.world, noise)
        self.model.update(settings=self.settings, physics=self._physics(), noise=self.noise.describe(), command=parser is not None)
        self.model_bytes = json.dumps(self.model, separators=(",", ":")).encode()
        self.face = deque(maxlen=250)  # (t, the paddle face's true centre)
        self.cmd = queue.Queue(maxsize=8)
        self.clients, self.lock = set(), threading.Lock()
        self.shot = self.last = self.pending = None
        self.incoming = None  # a ball that leaves a little later: (time, ball, rally); the player's hit in a rally, or a throw after `rest`
        self.t_free = -math.inf  # the last ball's end
        self.keep = None  # a rally keeps its random world until then (the player may still hit the ball back)
        self.n, self.lag, self.alive = 0, 0.0, True
        inner = self.env._ball_events  # the env's outcome rules, with the contacts noted on the way

        def events(ev):
            self._contacts(ev)
            inner(ev)

        self.env._ball_events = events
        d = REPO / "logs" / "pingpong-game"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"game_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.jsonl"
        self.reset()
        self.world.start_play()
        self.warm_ms = self._warm_up()

    def _warm_up(self):
        """One ball before the page opens, not shown or saved: the planner's first call can take 0.3 s (compiling, loading the
        corrections), which would spoil the first throw. Returns that ball's longest planner time (ms)."""
        path, self.path = self.path, None
        self._launch([[3.1, -0.23, 1.66], [-4.1, 0.3, 1.0], [0.0, 0.0, 0.0]], False)
        for _ in range(int(5.0 / self.dt)):
            self.step()
            if self.shot is None:
                break
        ms = max((x for x in self.rt.shots[-1].get("compute_ms") or [0.0]), default=0.0) if self.rt.shots else 0.0
        self.reset()
        self.path, self.last, self.n, self.old_shots = path, None, 0, []
        self.env.results.clear()
        return ms

    def _physics(self):
        """The ball's constants, for the browser's aiming preview (the real flight is always the simulator's)."""
        b = self.env.ball
        T = b.table
        return dict(r=b.ball.radius, m=b.ball.mass, inertia=b.INERTIA_FACTOR, k_drag=b.ball.k_drag, k_magnus=b.ball.k_magnus, g=b.ball.gravity,
                    table=dict(cx=T.center_x, cy=T.center_y, h=T.height, l=T.length, w=T.width, e=T.restitution, mu=T.friction, net=T.net_height,
                               over=T.net_overhang), floor=dict(e=b.floor.restitution, mu=b.floor.friction))

    # ---- messages to the browsers
    def send(self, msg, only=None):
        data = f"data: {json.dumps(msg, separators=(',', ':'))}\n\n".encode()
        with self.lock:
            targets = [only] if only else list(self.clients)
        for q in targets:
            try:
                q.put_nowait(data)
            except queue.Full:  # a browser that does not keep up: it reconnects
                with self.lock:
                    self.clients.discard(q)

    def state(self):
        return dict(k="state", boot=self.boot, ready=self.shot is None and self.pending is None and self.incoming is None, can_repeat=self.last is not None, mount=self.noise.mount)

    def noise_state(self):
        return dict(k="noise", values=self.noise.values, preset=self.noise.preset, words=self.noise.command().split())

    # ---- the simulation thread
    def reset(self, seed=None):
        """The robot back in its ready pose at home; the world's clock goes on. seed: of the next throw's random numbers (None: new)."""
        env, rt = self.env, self.rt
        t = float(env.data.time) + 0.2
        self.world._cameras(t, hide_ball=True)  # (pictures of the old pose still on their way: dropped)
        self.noise.flush()
        self.incoming = self.keep = None
        self.noise.draw(random.getrandbits(32) if seed is None else seed)
        env.shot, env.ball_log = None, []
        env.ball.active[:] = False
        lib = rt.lib
        env.reset_to_ready(float(lib.ready_root_z[0]) + 0.016, lib.ready_root_quat[0], rt.jmap.to_motor(lib.ready_q[0]),
                           xy=self.start[:2], yaw_deg=self.start[2])
        env.data.time = t
        self.old_shots += rt.shots
        self.pipe.policy.reset()
        self.pipe.ctrl_manager.reset()
        self.world.next_launch = math.inf
        self.shot, self.t_reset = None, t

    def all_shots(self):
        return self.old_shots + list(self.rt.shots)

    REST = 1.0  # s from a ball's end to the next throw: the robot's tracker lets go of the old ball, the arm comes back

    def _launch(self, ball, again, rally=0):
        """rally: 0 = a single throw, 1 = the first ball of a rally, n = its n-th stroke, the player's."""
        np, w = self.np, self.world
        if self.keep is not None and rally < 2:  # a new throw after a rally: a new random world
            self.noise.draw(random.getrandbits(32))
        self.keep, w._was_active = None, False
        w.queue.clear()
        w.queue.append(tuple(np.array(x) for x in ball))
        w.cfg_ctrl.n_shots = w.k + 1
        w.next_launch = 0.0
        self.n += 1
        self.noise.launch(float(self.env.data.time), rally)
        self.shot = dict(id=self.n, ball=ball, again=again, t0=float(self.env.data.time), seed=self.noise.seed, drawn=self.noise.drawn,
                         noise=self.noise.command(), n_shots=len(self.rt.shots), n_busy=self.rt.n_busy,
                         contacts=[], result=None, t_end=None, rally=rally, n_results=len(self.env.results))
        self.last, self.last_seed = ball, self.noise.seed
        self.send(dict(k="launch", id=self.n, t=self.shot["t0"], again=again, rally=rally, mount=self.noise.mount))

    def _contacts(self, ev):
        s = self.shot
        if s is None:
            return
        for k in ("table_hit", "paddle_hit", "body_hit", "net_hit", "floor_hit"):
            if ev.get(k):
                if k == "paddle_hit" and s["rally"] and "paddle" not in s["contacts"]:  # on its way back: the page shows it from here
                    b = self.env.ball
                    self.send(dict(k="hit", id=s["id"], t=round(float(self.env.data.time), 4), p=b.pos[0].tolist(), v=b.vel[0].tolist(), w=b.spin[0].tolist(),
                                   k_drag=float(b.k_drag[0]), k_magnus=float(b.k_magnus[0]), e=float(b.table_e[0]), mu=float(b.table_mu[0])))
                s["contacts"].append((k[:-4] if k != "table_hit" else "near" if ev.get("side", 0) < 0 else "far"))

    def commands(self):
        while True:
            try:
                kind, d = self.cmd.get_nowait()
            except queue.Empty:
                return
            if kind == "reset":
                self.pending = None
                self.reset()
                self.send(dict(k="reset"))
            elif kind == "noise":
                try:
                    self.noise.set(d.get("set"), d.get("preset"))
                except ValueError as e:  # (checked by the web thread already)
                    print(f"[game] noise refused: {e}", flush=True)
                if self.shot is None:  # else: from the next throw on
                    self.noise.draw(self.noise.seed)
                self.send(self.noise_state())
            elif kind == "hit":
                back = self.shot is None or bool((self.shot["result"] or {}).get("returned"))  # the robot has sent the ball over
                if back and self.keep_or_shot() and self.pending is None and self.incoming is None:
                    self.incoming = d
            elif self.shot is not None or self.pending is not None or self.incoming is not None:
                pass  # a ball is in play
            elif kind == "throw":
                self.incoming = (self.t_free + self.REST, *d)  # (long past: now)
            elif kind == "again" and self.last is not None:  # the same ball from the same start: the robot at home, at rest
                self.reset(self.last_seed if d[0] else None)
                self.pending = (self.last, d[1])
                self.send(dict(k="reset"))
            self.send(self.state())

    def keep_or_shot(self):
        """Is a rally on? (the last ball belonged to one and may still come back)"""
        return self.keep is not None or (self.shot is not None and self.shot["rally"] > 0)

    def _fly(self, ball, dt):
        """The ball dt s after the player's hit (the hit's message came that late; no contact is that near)."""
        import torch

        b, T = self.env.ball, lambda x: torch.tensor([x], dtype=torch.float32)
        p, v, w = (T(x) for x in ball)
        while dt > 1e-6:
            h = min(dt, 0.0025)
            p, v = b._flight(p, v, w, torch.full((1, 1), h))
            dt -= h
        return [p[0].tolist(), v[0].tolist(), ball[2]]

    def step(self):
        env, np = self.env, self.np
        self.commands()
        now = float(env.data.time)
        if self.pending is not None and now - self.t_reset > 1.2:
            (ball, rally), self.pending = self.pending, None
            self._launch(ball, True, rally)
        if self.incoming is not None and now >= self.incoming[0] - 1e-9:
            (t_hit, ball, n), self.incoming = self.incoming, None
            if self.shot is not None:
                self._finish(now)
            self._launch(self._fly(ball, min(now - t_hit, 0.25)) if n > 1 else ball, False, n)
        elif self.keep is not None and now > self.keep and self.shot is None:  # nobody hit it back
            self.keep = None
            self.noise.draw(random.getrandbits(32))
        if not self.noise.frozen(now):
            self.pipe.step()
        self.face.append((float(env.data.time), env.data.xpos[self.noise.face].copy()))
        t, sw = float(env.data.time), self.rt.swing
        f = dict(k="f", t=round(t, 4), q=[round(float(v), 4) for v in env.data.qpos], lag=round(self.lag, 3))
        if self.shot is not None and env.ball_log:
            f["b"] = [[round(ts, 4)] + [round(float(v), 4) for v in p] for ts, p, _ in env.ball_log if ts > now + 1e-9]
        if sw.mode == 1:
            f["tp"] = [round(float(v), 3) for v in sw.tp]
        if self.noise.seen:  # where the cameras saw the ball
            f["s"], self.noise.seen[:] = list(self.noise.seen), []
        self.send(f)
        self._outcome(t)
        g = env.base_quat  # (x, y, z, w)
        up = 1.0 - 2.0 * (float(g[0]) ** 2 + float(g[1]) ** 2)
        if env.fallen or up < self.cos_tilt or not np.isfinite(env.data.qpos).all():
            if self.shot is not None:
                self.shot["fell"] = True
                self._finish(t)
            self.reset()
            self.send(dict(k="reset", fell=True))
            self.send(self.state())

    def _outcome(self, t):
        s, env = self.shot, self.env
        if s is None:
            return
        if s["result"] is None and len(env.results) > s["n_results"]:
            s["result"], s["t_end"] = env.results[-1], t
            b = env.ball  # the browser lets the ball fly on from here
            self.send(dict(k="ball_end", id=s["id"], t=round(t, 4), p=b.pos[0].tolist(), v=b.vel[0].tolist(), w=b.spin[0].tolist()))
        if s["result"] is not None:
            recs = self.rt.shots[s["n_shots"]:]
            if (all("end" in r for r in recs) and self.rt.swing.mode == 0) or t - s["t_end"] > 1.5:
                self._finish(t)

    def _paddle(self, rec):
        """Where the paddle really was (its true place, not the robot's own idea of it) against the plan at the planned hit time."""
        np = self.np
        if not rec or not rec.get("played") or not rec.get("plans") or not rec.get("steps"):
            return {}
        p = rec["plans"][-1]
        t, F, ts = np.array([x[0] for x in self.face]) - float(rec["t_origin"]), np.array([x[1] for x in self.face]), float(p["t_strike"])
        if not t[0] <= ts <= t[-1]:
            return {}
        e = np.array([np.interp(ts, t, F[:, j]) for j in range(3)]) - np.array(p["p_face"], float)
        v = np.array(p["v_racket"], float)
        sp = max(float(np.linalg.norm(v)), 1e-6)
        along = float(e @ v / sp)
        return dict(off_mm=round(1000 * float(np.linalg.norm(e))), late_ms=round(-1000 * along / sp),
                    side_mm=round(1000 * float(np.linalg.norm(e - along * v / sp))), plans=len(rec["plans"]),
                    t_hit=round(float(rec["t_origin"]) + ts, 4), plan_p=np.round(p["p_face"], 4).tolist(), face_p=np.round(e + np.array(p["p_face"], float), 4).tolist())

    def _finish(self, t):
        s, self.shot, self.t_free = self.shot, None, t
        self.world.next_launch = math.inf
        recs, C = self.rt.shots[s["n_shots"]:], s["contacts"]
        rec = next((r for r in recs if r.get("played")), recs[-1] if recs else None)
        hit = "paddle" in C
        before, after = (C[:C.index("paddle")], C[C.index("paddle") + 1:]) if hit else (C, [])
        serve = "far" in before and (("near" not in before) or before.index("far") < before.index("near"))
        valid = hit or "near" in before
        r = s["result"] or {}
        why = None
        if s.get("fell"):
            oc = "fell"
        elif r.get("returned"):
            oc = "returned"
        elif hit:
            oc = "hit"
            why = next((x for x in after if x in ("net", "near", "floor")), "lost")
        elif not valid:
            oc = "bad_throw"
            why = "net" if "net" in before else "own" if "far" in before else "body" if "body" in before else "out"
        elif rec is not None and rec.get("played"):
            oc = "missed"
        else:
            oc = "no_swing"
            why = "busy" if rec is None and self.rt.n_busy > s["n_busy"] else "not_seen" if rec is None else "serve" if serve else "no_plan"
        out = dict(k="result", id=s["id"], outcome=oc, why=why, valid=valid, serve=serve, again=s["again"], t=round(t, 4),
                   swing=(rec or {}).get("swing"), end=(rec or {}).get("end"), contacts=C, **self._paddle(rec))
        ms = [float(x[-1] if isinstance(x, (list, tuple)) else x) for x in (rec or {}).get("compute_ms") or []]
        out.update(drawn=s["drawn"], froze=self.noise.froze, first_plan_s=(rec or {}).get("first_plan_s"), compute_ms=[round(sorted(ms)[len(ms) // 2], 1), round(max(ms), 1)] if ms else None)
        if self.path is None:  # (the warm-up)
            return
        if s["rally"] and oc == "returned":
            self.keep = t + 3.0
        else:
            self.noise.draw(random.getrandbits(32))  # now, so that the robot stands still in the next throw's world when it comes
        self.send(out)
        self.send(self.state())
        late = f"; paddle {out['off_mm']} mm from its plan, {abs(out['late_ms'])} ms {'late' if out['late_ms'] >= 0 else 'early'}" if "off_mm" in out else ""
        print(f"[game] throw {out['id']}: {oc.replace('_', ' ')}{f' ({why})' if why else ''}{late}", flush=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(dict({k: v for k, v in out.items() if k != "k"}, p0=s["ball"][0], v0=s["ball"][1], w0=s["ball"][2], seed=s["seed"], noise=s["noise"], rally=s["rally"],
                                     date=time.strftime("%Y-%m-%d %H:%M:%S"), settings=self.settings)) + "\n")

    def run(self):
        """Real time, while a browser watches; without one the world stands still."""
        t_next = time.perf_counter()
        while self.alive:
            if not self.clients:
                time.sleep(0.05)
                t_next = time.perf_counter()
                continue
            self.step()
            t_next += self.dt
            slack = t_next - time.perf_counter()
            self.lag = max(0.0, -slack)
            if slack > 0:
                time.sleep(slack)
            elif slack < -0.25:  # far behind (a busy computer): the game slows down instead of hurrying after the clock
                t_next = time.perf_counter()


TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}


def handler(game):
    from pingpong_noise import check

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, body=b"", ctype="text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/events":
                return self.events()
            if path == "/ping":
                return self.reply(204)
            if path == "/options":
                return self.reply(200, json.dumps(command.options(game.env.joint_names)).encode(), "application/json")
            if path == "/model.json":
                return self.reply(200, game.model_bytes, "application/json")
            files = {f.name: f for f in WEB.iterdir() if f.suffix in TYPES}
            f = files.get("index.html" if path == "/" else path[1:])
            return self.reply(200, f.read_bytes(), TYPES[f.suffix]) if f else self.reply(404, b"not found")

        def events(self):
            q = queue.Queue(maxsize=500)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with game.lock:
                game.clients.add(q)
            game.send(game.state(), only=q)
            game.send(game.noise_state(), only=q)
            try:
                while q in game.clients or not q.empty():
                    try:
                        self.wfile.write(q.get(timeout=2.0))
                    except queue.Empty:
                        self.wfile.write(b": alive\n\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with game.lock:
                    game.clients.discard(q)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 4096:
                self.close_connection = True
                return self.reply(413)
            body = self.rfile.read(n)
            origin = self.headers.get("Origin")
            if origin and origin.split("//")[-1] != self.headers.get("Host"):  # another web page must not throw balls
                return self.reply(403)
            try:
                kind = self.path[1:]
                if kind == "throw":
                    d = json.loads(body)
                    d = d if isinstance(d, dict) else {}
                    game.cmd.put_nowait((kind, (check_throw(d), int(d.get("rally") is True))))
                elif kind == "hit":  # the player's paddle: {p, v, w, t: the simulator's time, n: the rally's stroke number}
                    d = json.loads(body)
                    ball, t, n = check_throw(d if isinstance(d, dict) else {}), d.get("t"), d.get("n")
                    if type(n) is not int or not 2 <= n < 10**6 or isinstance(t, bool) or not isinstance(t, (int, float)) or not abs(t - float(game.env.data.time)) < 1.0:
                        raise ValueError("t: about now, n: a stroke number")
                    game.cmd.put_nowait((kind, (float(t), ball, n)))
                elif kind == "again":  # {"luck": true}: with the same random numbers too
                    d = json.loads(body) if body else {}
                    game.cmd.put_nowait((kind, (isinstance(d, dict) and d.get("luck") is True, int(isinstance(d, dict) and d.get("rally") is True))))
                elif kind == "run":  # {"cmd": the command's text}: ends this game and starts that one
                    d = json.loads(body)
                    if not isinstance(d, dict) or not isinstance(d.get("cmd"), str):
                        raise ValueError("cmd: the command's text")
                    command.next_args = command.check_command(d["cmd"], game.parser, game.env.joint_names, *game.address)
                    self.reply(204)
                    game.alive = False
                    return None
                elif kind == "reset":
                    game.cmd.put_nowait((kind, None))
                elif kind == "noise":
                    d = json.loads(body)
                    if not isinstance(d, dict) or not isinstance(d.get("set") or {}, dict) or not (d.get("preset") is None or d["preset"] in game.noise.presets):
                        raise ValueError("noise: {preset, set}")
                    check(d.get("set") or {})
                    game.cmd.put_nowait((kind, d))
                else:
                    return self.reply(404)
            except ValueError as e:
                return self.reply(400, str(e).encode())
            except queue.Full:
                return self.reply(429)
            return self.reply(204)

    return H


def play(game, host, port):
    """Until Ctrl-C: the page and the simulation."""
    game.address = (host, port)
    srv = ThreadingHTTPServer((host, port), handler(game))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"\n=== the game: open http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port} in a browser (Ctrl-C ends it)\n"
          f"    throws are saved in {game.path}\n", flush=True)
    command.opened = True
    try:
        game.run()
    finally:
        srv.shutdown()
