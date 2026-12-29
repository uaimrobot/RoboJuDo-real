// MuJoCo's forward kinematics (mj_kinematics) for the free and hinge joints of the page's model (pingpong_game.py model_json()).
// Quaternions are [w, x, y, z] as in MuJoCo. (From humanoid-pingpong's dashboard.)

export function qmul(a, b, out = new Float64Array(4)) {
  const [aw, ax, ay, az] = a, [bw, bx, by, bz] = b;
  out[0] = aw * bw - ax * bx - ay * by - az * bz;
  out[1] = aw * bx + ax * bw + ay * bz - az * by;
  out[2] = aw * by - ax * bz + ay * bw + az * bx;
  out[3] = aw * bz + ax * by - ay * bx + az * bw;
  return out;
}

export function qrot(q, v, out = new Float64Array(3)) {
  // v rotated by the unit quaternion q
  const [w, x, y, z] = q, [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[0] = vx + w * tx + (y * tz - z * ty);
  out[1] = vy + w * ty + (z * tx - x * tz);
  out[2] = vz + w * tz + (x * ty - y * tx);
  return out;
}

export function qnorm(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
  return q;
}

// The 3 x 3 rotation (row-major) of a unit quaternion.
export function qmat(q, out = new Float64Array(9)) {
  const [w, x, y, z] = q;
  out[0] = 1 - 2 * (y * y + z * z); out[1] = 2 * (x * y - w * z); out[2] = 2 * (x * z + w * y);
  out[3] = 2 * (x * y + w * z); out[4] = 1 - 2 * (x * x + z * z); out[5] = 2 * (y * z - w * x);
  out[6] = 2 * (x * z - w * y); out[7] = 2 * (y * z + w * x); out[8] = 1 - 2 * (x * x + y * y);
  return out;
}

const FREE = 0, HINGE = 3;

export class Kinematics {
  constructor(model) {
    this.m = model;
    const nb = model.bodies.length, ng = model.geoms.length;
    this.xpos = new Float64Array(nb * 3);
    this.xquat = new Float64Array(nb * 4);
    this.gpos = new Float64Array(ng * 3);
    this.gquat = new Float64Array(ng * 4);
    this.qpos = Float64Array.from(model.qpos0);
    for (let b = 0; b < nb; b++) this.xquat[b * 4] = 1;
  }

  // qpos: the model's whole qpos (nq). Fills xpos/xquat (bodies) and gpos/gquat (geoms), world frame.
  compute(qpos = this.qpos) {
    const { bodies, joints, geoms, qpos0 } = this.m;
    const P = this.xpos, Q = this.xquat, t3 = new Float64Array(3), t4 = new Float64Array(4), ql = new Float64Array(4);
    for (let b = 1; b < bodies.length; b++) {
      const B = bodies[b], p = B.parent;
      let pos = [P[p * 3] , P[p * 3 + 1], P[p * 3 + 2]];
      let quat = [Q[p * 4], Q[p * 4 + 1], Q[p * 4 + 2], Q[p * 4 + 3]];
      const first = B.joints.length ? joints[B.joints[0]] : null;
      if (first && first.type === FREE) {
        const a = first.adr;
        pos = [qpos[a], qpos[a + 1], qpos[a + 2]];
        quat = qnorm([qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6]]);
      } else {
        qrot(quat, B.pos, t3);
        pos = [pos[0] + t3[0], pos[1] + t3[1], pos[2] + t3[2]];
        quat = Array.from(qmul(quat, B.quat, t4));
        for (const j of B.joints) {
          const J = joints[j];
          if (J.type !== HINGE) continue;
          qrot(quat, J.pos, t3);
          const anchor = [pos[0] + t3[0], pos[1] + t3[1], pos[2] + t3[2]];
          const ang = qpos[J.adr] - qpos0[J.adr], s = Math.sin(ang / 2), c = Math.cos(ang / 2);
          const ax = J.axis, n = Math.hypot(ax[0], ax[1], ax[2]) || 1;
          ql[0] = c; ql[1] = s * ax[0] / n; ql[2] = s * ax[1] / n; ql[3] = s * ax[2] / n;
          quat = Array.from(qmul(quat, ql, t4));
          qrot(quat, J.pos, t3);
          pos = [anchor[0] - t3[0], anchor[1] - t3[1], anchor[2] - t3[2]];
        }
        qnorm(quat);
      }
      P.set(pos, b * 3);
      Q.set(quat, b * 4);
    }
    const G = this.gpos, GQ = this.gquat;
    for (let g = 0; g < geoms.length; g++) {
      const b = geoms[g].body, q = [Q[b * 4], Q[b * 4 + 1], Q[b * 4 + 2], Q[b * 4 + 3]];
      qrot(q, geoms[g].pos, t3);
      G[g * 3] = P[b * 3] + t3[0]; G[g * 3 + 1] = P[b * 3 + 1] + t3[1]; G[g * 3 + 2] = P[b * 3 + 2] + t3[2];
      GQ.set(qmul(q, geoms[g].quat, t4), g * 4);
    }
  }
}
