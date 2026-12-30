// The player's own paddle: the ball the robot sends back is hit back to it, so that a rally goes on.
//
// The page shows the simulator a little late, and a hit takes time to get there. So from the robot's hit on, the ball's way is computed here
// (ball.js, the simulator's own numbers) and shown a little early: the player's hit then reaches the simulator before its ball is there. On the
// way to the robot the ball falls back to the simulator's time. The robot sees each hit as a new ball, thrown from where the paddle met it.
import { Ball } from "./ball.js";

export const REACH = { easy: 0.25, normal: 0.16, real: 0.095 };  // m, the ball's centre from the paddle's (real: blade 0.075 + ball 0.02)
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const REST_X = 3.4;

export class Rally {
  constructor({ physics, post, settings, over }) {
    Object.assign(this, { physics, post, settings, over });  // settings(): {speed, top, side, high}; over(who, strokes): the rally has ended
    this.mode = "off"; this.reach = "normal"; this.best = 0; this.rtt = 0.03; this.rtts = [];
    this.pos = [REST_X, 0, 1.05]; this.trail = []; this.swing = -1; this.stop();
  }

  stop() { this.fl = this.out = null; this.strokes = 0; this.ahead = 0; }
  get on() { return this.mode !== "off"; }
  get busy() { return this.on && !!(this.fl && !this.fl.dead || this.out); }

  async ping() {  // how long the way to the simulator and back takes (s)
    const t = performance.now();
    try { await fetch("ping"); } catch { return; }
    this.rtts.push((performance.now() - t) / 1000);
    if (this.rtts.length > 7) this.rtts.shift();
    this.rtt = [...this.rtts].sort((a, b) => a - b)[this.rtts.length >> 1];
  }

  start() { this.stop(); this.strokes = 1; }  // a throw begins a rally: stroke 1

  robotHit(m) {  // {t, p, v, w, k_drag, k_magnus, e, mu}: the ball as it leaves the robot's paddle
    if (!this.on) return;
    const { table } = this.physics, B = new Ball({ ...this.physics, k_drag: m.k_drag, k_magnus: m.k_magnus, table: { ...table, e: m.e, mu: m.mu } });
    const f = B.fly(m.p, m.v, m.w, 2.5), far = f.hits.findIndex((h) => h.what === "far"), good = far >= 0 && f.hits.slice(0, far).every((h) => h.what === "net");
    this.out = null;
    this.fl = { t0: m.t, pts: f.pts, meet: null, good, dead: false };
    if (!good) return;
    const next = f.hits[far + 1], t1 = f.hits[far].t + 0.03, t2 = (next ? next.t : 2.5) - 0.03;
    let best = 1e9;  // where to meet it: between its bounce and the next contact, near the table's end, at a comfortable height
    f.pts.forEach((q, i) => {
      const c = Math.abs(q[3] - 1.08) + 0.5 * Math.abs(q[1] - 3.35);
      if (q[0] > t1 && q[0] < t2 && c < best) { best = c; this.fl.meet = { t: m.t + q[0], p: q.slice(1), v: f.vel[i][0], w: f.vel[i][1] }; }
    });
    if (!this.fl.meet) this.fl.good = false;
  }

  result(r) {  // the simulator's word on the robot's stroke
    if (!this.on || !this.strokes) return;
    if (r.outcome === "returned") { this.strokes++; return; }
    this.end(r.outcome === "bad_throw" ? "you" : "robot");
  }

  end(who) {
    const n = this.strokes;
    this.best = Math.max(this.best, n);
    if (this.fl) this.fl.dead = true;
    this.out = null; this.strokes = 0;
    if (n) this.over(who, n);
  }

  // Once per picture. t: the simulator time shown; ray: [eye, direction] of the cursor or null.
  update(t, dt, ray) {
    if (!this.on) return;
    const m = this.fl && !this.fl.dead && this.fl.good ? this.fl.meet : null, lead = clamp(0.12 + this.rtt, 0.12, 0.3);
    if (m) this.ahead = lead * clamp((t - this.fl.t0) / (0.7 * (m.t - this.fl.t0)), 0, 1);
    else this.ahead = Math.max(0, this.ahead - dt * 0.45);
    const tb = t + this.ahead, x = m ? m.p[0] : REST_X;
    this.pos[0] += clamp(x - this.pos[0], -4 * dt, 4 * dt);
    if (this.mode === "auto") { for (const i of [1, 2]) this.pos[i] += ((m ? m.p[i] : [0, 0, 1.05][i]) - this.pos[i]) * Math.min(1, 9 * dt); }
    else if (ray) {
      const s = (this.pos[0] - ray[0][0]) / ray[1][0];
      if (s > 0 && Number.isFinite(s)) { this.pos[1] = clamp(ray[0][1] + s * ray[1][1], -1.6, 1.6); this.pos[2] = clamp(ray[0][2] + s * ray[1][2], 0.5, 2.0); }
    }
    this.trail.push([performance.now() / 1000, this.pos[1], this.pos[2]]);
    while (this.trail.length > 2 && this.trail[this.trail.length - 1][0] - this.trail[0][0] > 0.12) this.trail.shift();
    if (this.swing >= 0) { this.swing += dt; if (this.swing > 0.3) this.swing = -1; }
    if (m && tb >= m.t) {
      this.missBy = Math.hypot(this.pos[1] - m.p[1], this.pos[2] - m.p[2]);
      if (this.mode === "auto" || this.missBy <= REACH[this.reach]) this.hit(m); else this.end("you");
    } else if (this.out && t - this.out.t0 > 1.5 && !this.out.told) this.end("lost");  // (the simulator never took it)
  }

  hit(m) {  // the paddle's sideways way steers, moving it up makes the ball faster
    const a = this.trail[0], b = this.trail[this.trail.length - 1], T = Math.max(0.03, b[0] - a[0]), S = this.settings(), auto = this.mode === "auto";
    const vy = auto ? 0 : (b[1] - a[1]) / T, vz = auto ? 0 : (b[2] - a[2]) / T, B = new Ball(this.physics);
    const goal = [1.15, auto ? 0.5 * Math.random() - 0.25 : clamp(0.2 * vy, -0.5, 0.5)], speed = clamp(S.speed + clamp(0.25 * vz, -0.5, 1), 3.5, 8);
    let best = null;
    for (const [ds, high] of [[0, S.high], [0.4, S.high], [0.8, S.high], [-0.5, S.high], [0, true], [0.6, true]]) {
      const c = B.aim(m.p, goal, speed + ds, { top: S.top, side: S.side }, high), f = B.fly(m.p, c.v, c.w, 1.6);
      best ??= { ...c, f };
      if (c.ok && f.hits[0]?.what === "near") { best = { ...c, f }; break; }
    }
    this.strokes++;
    this.fl.dead = true;
    this.out = { t0: m.t, pts: best.f.pts, told: false };
    this.swing = 0; this.goal = goal;
    this.post("hit", { p: m.p, v: best.v, w: best.w, t: m.t, n: this.strokes });
  }

  launched(shot) {  // the simulator has it: what was shown before it, for the picture and the replay
    if (!this.out) return;
    this.out.told = true;
    shot.pts = this.out.pts.filter((q) => this.out.t0 + q[0] < shot.t0).map((q) => [q[0] + this.out.t0, ...q.slice(1)]);
  }

  // Where the ball is in the picture at simulator time t: [x, y, z], null (not in play), or undefined (the simulator's own ball).
  ball(t, simBall) {
    const tb = t + this.ahead, at = (F) => {
      const q = (tb - F.t0) / 0.0025, i = Math.floor(q), a = F.pts[i], b = F.pts[i + 1];
      return i < 0 ? undefined : b ? [1, 2, 3].map((k) => a[k] + (q - i) * (b[k] - a[k])) : null;
    };
    if (!this.on) return undefined;
    if (this.fl && t >= this.fl.t0 && !this.out) return at(this.fl);
    if (this.out) return (this.out.told && simBall(tb)) || at(this.out) || undefined;
    return undefined;
  }

  tail(t, s = 0.3) {  // the last way of a ball this page computes
    const F = this.out ?? (this.fl && t >= this.fl.t0 ? this.fl : null), tb = t + this.ahead, r = [];
    if (F) for (const q of F.pts) if (q[0] + F.t0 <= tb && q[0] + F.t0 > tb - s) r.push(q[1], q[2], q[3]);
    return r;
  }
}
