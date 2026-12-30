// The ball's flight and bounces, as pingpong/ball/ball_physics.py computes them (table, net and floor; no robot): the aiming preview,
// and the ball's way on after the simulator has scored it. The numbers come from the simulator (model.json "physics").
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const axpy = (a, s, b) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];

export class Ball {
  constructor(phys) { this.c = phys; }

  accel(v, w) {
    const { k_drag, k_magnus, g } = this.c, s = -k_drag * Math.hypot(...v), m = cross(w, v);
    return [s * v[0] + k_magnus * m[0], s * v[1] + k_magnus * m[1], s * v[2] + k_magnus * m[2] - g];
  }

  bounce(v, w, n, e, mu) {
    const { m, r, inertia } = this.c, I = inertia * m * r * r, vn = dot(v, n), jn = -(1 + e) * m * vn;
    const u = axpy(v, -r, cross(w, n)), ut = axpy(u, -dot(u, n), n), us = Math.hypot(...ut) || 1e-12;
    const k = Math.min(m / (1 + (m * r * r) / I), (mu * Math.abs(jn)) / us), jt = [-k * ut[0], -k * ut[1], -k * ut[2]];
    return [axpy(axpy(v, jn / m, n), 1 / m, jt), axpy(w, -r / I, cross(n, jt))];
  }

  // From p, v, w: {pts: [[t, x, y, z], ...], hits: [{what, t, p}]}. stop(state) -> true ends it.
  fly(p, v, w, tMax = 2, stop = null, h = 0.0025) {
    const { r, table: T, floor } = this.c, pts = [[0, ...p]], hits = [], vel = [[v, w]];  // vel: speed and spin at each point
    const x0 = T.cx - T.l / 2, x1 = T.cx + T.l / 2, hy = T.w / 2, top = T.h + r;
    for (let k = 1; k * h <= tMax; k++) {
      const v1 = axpy(v, h, this.accel(axpy(v, h / 2, this.accel(v, w)), w));
      const q = [0, 1, 2].map((i) => p[i] + (h / 2) * (v[i] + v1[i]));
      let hit = null, tau = 2;
      const plane = (what, a, b, ok, n, e, mu) => {  // the signed distances a -> b to a surface: crossed within this step?
        if (!(a >= -1e-9 && b < 0)) return;
        const s = Math.max(0, a) / Math.max(a - b, 1e-12), c = axpy(p, s, axpy(q, -1, p));
        if (s < tau && ok(c)) { tau = s; hit = { what, c, n, e, mu }; }
      };
      plane("table", p[2] - top, q[2] - top, (c) => c[0] > x0 && c[0] < x1 && Math.abs(c[1] - T.cy) < hy, [0, 0, 1], T.e, T.mu);
      plane("floor", p[2] - r, q[2] - r, () => true, [0, 0, 1], floor.e, floor.mu);
      const sd = p[0] >= T.cx ? 1 : -1;
      plane("net", sd * (p[0] - T.cx) - r, sd * (q[0] - T.cx) - r,
        (c) => c[2] < T.h + T.net + r && c[2] > T.h && Math.abs(c[1] - T.cy) < hy + T.over, [sd, 0, 0], 0.1, 0.6);
      if (hit) {
        [v, w] = this.bounce(v1, w, hit.n, hit.e, hit.mu);
        p = axpy(hit.c, h * (1 - tau), v);
        for (const [i, lim] of hit.what === "net" ? [] : [[2, hit.what === "table" ? top : r]]) p[i] = Math.max(p[i], lim);
        hits.push({ what: hit.what === "table" ? (hit.c[0] < T.cx ? "near" : "far") : hit.what, t: (k - 1 + tau) * h, p: hit.c });
      } else { p = q; v = v1; }
      pts.push([k * h, ...p]);
      vel.push([v, w]);
      if (stop && stop({ p, v, hits })) break;
    }
    return { pts, hits, vel, v, w };
  }

  // Where a throw first comes down to the table top's height: [x, y].
  land(p, v, w) {
    const top = this.c.table.h + this.c.r, h = 0.005;
    for (let k = 0; k < 600; k++) {
      const v1 = axpy(v, h, this.accel(axpy(v, h / 2, this.accel(v, w)), w)), q = [0, 1, 2].map((i) => p[i] + (h / 2) * (v[i] + v1[i]));
      if (q[2] < top && v1[2] < 0) { const s = Math.max(0, Math.min(1, (p[2] - top) / Math.max(p[2] - q[2], 1e-9))); return [p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])]; }
      p = q; v = v1;
    }
    return [p[0], p[1]];
  }

  // The throw from p at `speed` that first lands on (x, y): {v, w, ok}. spin = {top, side} in rev/s (top > 0: topspin; side > 0: curves
  // to the thrower's right). high: the lobbed one of the two angles. ok = false: that far is not possible at this speed (the best is returned).
  aim(p, [x, y], speed, spin, high) {
    const dist = Math.hypot(x - p[0], y - p[1]) || 1e-6;
    let yaw = Math.atan2(y - p[1], x - p[0]), best = null;
    const make = (pitch) => {
      const d = [Math.cos(yaw), Math.sin(yaw), 0], c = Math.cos(pitch), W = 2 * Math.PI;
      return { v: [speed * c * d[0], speed * c * d[1], speed * Math.sin(pitch)], w: [-d[1] * spin.top * W, d[0] * spin.top * W, -spin.side * W] };
    };
    for (let pass = 0; pass < 4; pass++) {
      const err = (a) => { const b = make(a), q = this.land(p, b.v, b.w); return Math.hypot(q[0] - p[0], q[1] - p[1]) - dist; };
      const A = [], E = [];
      for (let a = -85; a <= 80; a += 5) { A.push((a * Math.PI) / 180); E.push(err(A[A.length - 1])); }
      let k = -1;
      for (let i = 0; i + 1 < A.length; i++) if (E[i] * E[i + 1] <= 0) { k = i; if (!high) break; }
      let a;
      const ok = k >= 0;
      if (ok) {
        let lo = A[k], hi = A[k + 1];
        const up = E[k] < 0;
        for (let i = 0; i < 14; i++) { a = (lo + hi) / 2; if (err(a) < 0 === up) lo = a; else hi = a; }
      } else a = A[E.indexOf(Math.max(...E))];
      best = { ...make(a), ok };
      const q = this.land(p, best.v, best.w), dy = Math.atan2(y - p[1], x - p[0]) - Math.atan2(q[1] - p[1], q[0] - p[0]);
      if (Math.abs(dy) < 5e-4) break;
      yaw += Math.atan2(Math.sin(dy), Math.cos(dy));  // (side spin curves the flight: aim off by as much)
    }
    return best;
  }
}
