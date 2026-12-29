// (From humanoid-pingpong's dashboard, plus triangles().) A small WebGL2 renderer: lit primitives (box, sphere, cylinder, capsule), a grid floor, soft blob shadows, round
// point sprites and lines. z is up, as in MuJoCo. Matrices are column-major Float32Array(16), quaternions [w, x, y, z].

// ---- math ------------------------------------------------------------------------------------------------------------------
export const v3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
};

export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far), m = new Float32Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = (far + near) * nf; m[11] = -1; m[14] = 2 * far * near * nf;
  return m;
}

export function lookAt(eye, target, up) {
  const z = v3.norm(v3.sub(eye, target));
  let x = v3.cross(up, z);
  if (Math.hypot(...x) < 1e-6) x = v3.cross([0, 1, 0], z);
  x = v3.norm(x);
  const y = v3.cross(z, x), m = new Float32Array(16);
  m[0] = x[0]; m[4] = x[1]; m[8] = x[2];
  m[1] = y[0]; m[5] = y[1]; m[9] = y[2];
  m[2] = z[0]; m[6] = z[1]; m[10] = z[2];
  m[12] = -v3.dot(x, eye); m[13] = -v3.dot(y, eye); m[14] = -v3.dot(z, eye); m[15] = 1;
  return m;
}

export function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}

// Rotation (row-major 3 x 3) of the unit quaternion q = [w, x, y, z].
function rot(q) {
  const [w, x, y, z] = q;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}

// Model matrix and its normal matrix (rotation * inverse scale), for a pose and a per-axis scale.
export function poseMatrix(p, q, s = [1, 1, 1]) {
  const R = rot(q), M = new Float32Array(16), N = new Float32Array(9);
  for (let c = 0; c < 3; c++) {
    for (let r = 0; r < 3; r++) { M[c * 4 + r] = R[r * 3 + c] * s[c]; N[c * 3 + r] = R[r * 3 + c] / s[c]; }
  }
  M[12] = p[0]; M[13] = p[1]; M[14] = p[2]; M[15] = 1;
  return { M, N };
}

// The quaternion that turns +z onto the direction n.
export function quatFromZ(n) {
  const z = v3.norm(n), d = z[2];
  if (d < -0.999999) return [0, 1, 0, 0];
  const a = v3.cross([0, 0, 1], z), w = 1 + d, l = Math.hypot(w, a[0], a[1], a[2]);
  return [w / l, a[0] / l, a[1] / l, a[2] / l];
}

// ---- geometry --------------------------------------------------------------------------------------------------------------
function boxGeom() {
  const P = [], N = [], I = [];
  const faces = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];
  for (const [ax, sg] of faces) {
    const u = (ax + 1) % 3, w = (ax + 2) % 3, b = P.length / 3;
    for (const [a, c] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const p = [0, 0, 0];
      p[ax] = sg; p[u] = a; p[w] = c * sg;
      P.push(...p);
      const n = [0, 0, 0]; n[ax] = sg; N.push(...n);
    }
    I.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return { P, N, I };
}

function sphereGeom(seg = 24, ring = 16) {
  const P = [], N = [], I = [];
  for (let r = 0; r <= ring; r++) {
    const th = (Math.PI * r) / ring;
    for (let s = 0; s <= seg; s++) {
      const ph = (2 * Math.PI * s) / seg, n = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
      P.push(...n); N.push(...n);
    }
  }
  for (let r = 0; r < ring; r++) for (let s = 0; s < seg; s++) {
    const a = r * (seg + 1) + s, b = a + seg + 1;
    I.push(a, b, a + 1, a + 1, b, b + 1);
  }
  return { P, N, I };
}

// Radius 1, z from -1 to 1, closed.
function cylinderGeom(seg = 32) {
  const P = [], N = [], I = [];
  for (let s = 0; s <= seg; s++) {
    const ph = (2 * Math.PI * s) / seg, c = Math.cos(ph), n = Math.sin(ph);
    P.push(c, n, -1, c, n, 1); N.push(c, n, 0, c, n, 0);
  }
  for (let s = 0; s < seg; s++) { const a = 2 * s; I.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
  for (const z of [-1, 1]) {
    const c0 = P.length / 3;
    P.push(0, 0, z); N.push(0, 0, z);
    for (let s = 0; s <= seg; s++) { const ph = (2 * Math.PI * s) / seg; P.push(Math.cos(ph), Math.sin(ph), z); N.push(0, 0, z); }
    for (let s = 0; s < seg; s++) z > 0 ? I.push(c0, c0 + 1 + s, c0 + 2 + s) : I.push(c0, c0 + 2 + s, c0 + 1 + s);
  }
  return { P, N, I };
}

// Radius r, the straight part from z = -h to h, along z.
function capsuleGeom(r, h, seg = 20, ring = 8) {
  const P = [], N = [], I = [], rows = [];
  for (let k = 0; k <= ring; k++) rows.push([Math.PI / 2 * (1 - k / ring), h]);
  for (let k = 0; k <= ring; k++) rows.push([-Math.PI / 2 * k / ring, -h]);
  for (const [lat, zc] of rows) {
    for (let s = 0; s <= seg; s++) {
      const ph = (2 * Math.PI * s) / seg, n = [Math.cos(lat) * Math.cos(ph), Math.cos(lat) * Math.sin(ph), Math.sin(lat)];
      P.push(r * n[0], r * n[1], zc + r * n[2]); N.push(...n);
    }
  }
  for (let k = 0; k < rows.length - 1; k++) for (let s = 0; s < seg; s++) {
    const a = k * (seg + 1) + s, b = a + seg + 1;
    I.push(a, b, a + 1, a + 1, b, b + 1);
  }
  return { P, N, I };
}

const quadGeom = () => ({ P: [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], N: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], I: [0, 1, 2, 0, 2, 3] });

// ---- shaders ---------------------------------------------------------------------------------------------------------------
const MESH_VS = `#version 300 es
in vec3 aPos; in vec3 aNrm;
uniform mat4 uVP, uM; uniform mat3 uN;
out vec3 vN; out vec3 vW;
void main() { vec4 w = uM * vec4(aPos, 1.0); vW = w.xyz; vN = uN * aNrm; gl_Position = uVP * w; }`;

const MESH_FS = `#version 300 es
precision highp float;
uniform vec4 uColor; uniform vec3 uEye; uniform vec3 uLight; uniform vec3 uFog; uniform float uEmit;
in vec3 vN; in vec3 vW; out vec4 o;
void main() {
  vec3 n = normalize(vN);  // (every shape is closed: only its outside is ever seen)
  vec3 l = normalize(uLight), v = normalize(uEye - vW), h = normalize(l + v);
  if (dot(n, v) < 0.0) n = -n;
  float hemi = 0.5 + 0.5 * n.z;
  vec3 amb = mix(vec3(0.20, 0.21, 0.24), vec3(0.50, 0.52, 0.56), hemi);
  float d = max(dot(n, l), 0.0);
  float s = pow(max(dot(n, h), 0.0), 40.0) * 0.28;
  float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.18;
  vec3 c = uColor.rgb * (amb + 0.70 * d) + vec3(s + rim) + uColor.rgb * uEmit;
  float f = clamp((length(uEye - vW) - 7.0) / 16.0, 0.0, 1.0);
  o = vec4(mix(c, uFog, f * 0.8), uColor.a);
}`;

const FLOOR_FS = `#version 300 es
precision highp float;
uniform vec3 uEye; uniform vec3 uFog; uniform vec3 uBase; uniform vec3 uLine; uniform vec3 uMajor;
in vec3 vN; in vec3 vW; out vec4 o;
float grid(vec2 p, float s, float w) {
  vec2 q = p / s, g = abs(fract(q - 0.5) - 0.5) / (fwidth(q) * w);
  return 1.0 - min(min(g.x, g.y), 1.0);
}
void main() {
  vec3 c = uBase;
  c = mix(c, uLine, grid(vW.xy, 0.5, 1.0) * 0.9);
  c = mix(c, uMajor, grid(vW.xy, 2.0, 1.4) * 0.9);
  float f = clamp((length(uEye - vW) - 5.0) / 18.0, 0.0, 1.0);
  o = vec4(mix(c, uFog, f), 1.0);
}`;

const BLOB_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
in vec3 vN; in vec3 vW; in vec3 vL; out vec4 o;
void main() { float r = length(vL.xy); o = vec4(uColor.rgb, uColor.a * (1.0 - smoothstep(0.15, 1.0, r))); }`;

const BLOB_VS = `#version 300 es
in vec3 aPos; in vec3 aNrm;
uniform mat4 uVP, uM; uniform mat3 uN;
out vec3 vN; out vec3 vW; out vec3 vL;
void main() { vL = aPos; vec4 w = uM * vec4(aPos, 1.0); vW = w.xyz; vN = uN * aNrm; gl_Position = uVP * w; }`;

const POINT_VS = `#version 300 es
in vec3 aPos;
uniform mat4 uVP; uniform float uSize; uniform float uScale; uniform float uMin;
void main() { vec4 c = uVP * vec4(aPos, 1.0); gl_Position = c; gl_PointSize = max(uMin, uSize * uScale / max(c.w, 0.05)); }`;

const POINT_FS = `#version 300 es
precision highp float;
uniform vec4 uColor; out vec4 o;
void main() { vec2 d = gl_PointCoord * 2.0 - 1.0; float r = dot(d, d); if (r > 1.0) discard;
  float shade = 0.75 + 0.25 * (1.0 - r); o = vec4(uColor.rgb * shade, uColor.a * (1.0 - smoothstep(0.7, 1.0, r))); }`;

// A tube with its own colour per vertex (the ball's path), lit like the meshes.
const TUBE_VS = `#version 300 es
in vec3 aPos; in vec3 aNrm; in vec4 aCol;
uniform mat4 uVP;
out vec3 vN; out vec3 vW; out vec4 vC;
void main() { vW = aPos; vN = aNrm; vC = aCol; gl_Position = uVP * vec4(aPos, 1.0); }`;

const TUBE_FS = `#version 300 es
precision highp float;
uniform vec3 uEye; uniform vec3 uLight; uniform vec3 uFog;
in vec3 vN; in vec3 vW; in vec4 vC; out vec4 o;
void main() {
  vec3 n = normalize(vN), l = normalize(uLight), v = normalize(uEye - vW), h = normalize(l + v);
  vec3 amb = mix(vec3(0.30, 0.31, 0.34), vec3(0.62, 0.64, 0.68), 0.5 + 0.5 * n.z);
  float d = max(dot(n, l), 0.0), s = pow(max(dot(n, h), 0.0), 32.0) * 0.35;
  vec3 c = vC.rgb * (amb + 0.55 * d) + vec3(s) + vC.rgb * 0.25;
  float f = clamp((length(uEye - vW) - 7.0) / 16.0, 0.0, 1.0);
  o = vec4(mix(c, uFog, f * 0.8), vC.a);
}`;

const LINE_VS = `#version 300 es
in vec3 aPos; in vec4 aCol; uniform mat4 uVP; out vec4 vC;
void main() { vC = aCol; gl_Position = uVP * vec4(aPos, 1.0); }`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vC; out vec4 o; void main() { o = vC; }`;

// ---- the renderer ----------------------------------------------------------------------------------------------------------
export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error("This browser has no WebGL2: the 3D view cannot be drawn.");
    this.gl = gl;
    this.canvas = canvas;
    this.mesh = this._prog(MESH_VS, MESH_FS);
    this.floor = this._prog(MESH_VS, FLOOR_FS);
    this.blob = this._prog(BLOB_VS, BLOB_FS);
    this.points = this._prog(POINT_VS, POINT_FS);
    this.lines = this._prog(LINE_VS, LINE_FS);
    this.tube = this._prog(TUBE_VS, TUBE_FS);
    this.tubeVao = gl.createVertexArray();
    this.tubeBuf = gl.createBuffer();
    this.tubeIdx = gl.createBuffer();
    this.geo = { box: this._geom(boxGeom()), sphere: this._geom(sphereGeom()), cylinder: this._geom(cylinderGeom()), quad: this._geom(quadGeom()),
      ball: this._geom(sphereGeom(32, 20)) };
    this.capsules = new Map();
    this.dyn = gl.createBuffer();
    this.dynVao = gl.createVertexArray();
    this.lineBuf = gl.createBuffer();
    this.lineVao = gl.createVertexArray();
    this.fog = [0.07, 0.075, 0.085];
    this.light = v3.norm([-0.35, 0.45, 1.0]);
    this.queue = [];
    this.pointsQ = [];
    this.linesQ = [];
    this.tubesQ = [];
  }

  _prog(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("shader: " + gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, 0, "aPos");
    gl.bindAttribLocation(p, 1, "aNrm");
    gl.bindAttribLocation(p, 2, "aCol");
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("program: " + gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }

  _geom({ P, N, I }) {
    const gl = this.gl, vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    for (const [loc, data] of [[0, P], [1, N]]) {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    }
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(I), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: I.length };
  }

  // A triangle mesh (V: Float32Array xyz, F: Uint16Array corners): each vertex's normal is its faces' area-weighted mean.
  triangles(V, F) {
    const N = new Float32Array(V.length);
    for (let i = 0; i < F.length; i += 3) {
      const [a, b, c] = [F[i] * 3, F[i + 1] * 3, F[i + 2] * 3], at = (k) => [V[k], V[k + 1], V[k + 2]];
      const n = v3.cross(v3.sub(at(b), at(a)), v3.sub(at(c), at(a)));
      for (const k of [a, b, c]) for (let j = 0; j < 3; j++) N[k + j] += n[j];
    }
    return this._geom({ P: V, N, I: F });
  }

  capsule(r, h) {
    const k = `${r.toFixed(5)}_${h.toFixed(5)}`;
    if (!this.capsules.has(k)) this.capsules.set(k, this._geom(capsuleGeom(r, h)));
    return this.capsules.get(k);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), c = this.canvas;
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.dpr = dpr;
    return [w, h];
  }

  // rect: the part of the canvas to draw in, {x, y, w, h} in CSS pixels from its top left (the whole canvas when null): flush()
  // clears and draws only there, so that two views can share the canvas.
  setCamera(eye, target, fovy = 0.75, rect = null) {
    const [W, H] = this.resize(), d = this.dpr;
    const r = rect || { x: 0, y: 0, w: this.canvas.clientWidth, h: this.canvas.clientHeight };
    this.rect = r;
    this.px = rect ? [Math.round(r.x * d), Math.round(H - (r.y + r.h) * d), Math.max(1, Math.round(r.w * d)), Math.max(1, Math.round(r.h * d))] : [0, 0, W, H];
    const w = this.px[2], h = this.px[3];
    this.eye = eye;
    this.view = lookAt(eye, target, [0, 0, 1]);
    this.proj = perspective(fovy, w / h, 0.03, 80);
    this.vp = mul(this.proj, this.view);
    this.pointScale = h / (2 * Math.tan(fovy / 2));
  }

  // Screen position (CSS pixels, from the canvas's top left) of a world point, or null behind the camera or outside the view's rect.
  project(p) {
    const m = this.vp, x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0.05) return null;
    const r = this.rect || { x: 0, y: 0, w: this.canvas.clientWidth, h: this.canvas.clientHeight };
    const sx = (x / w * 0.5 + 0.5) * r.w, sy = (1 - (y / w * 0.5 + 0.5)) * r.h;
    if (this.rect && (sx < 0 || sx > r.w)) return null;
    return [r.x + sx, r.y + sy];
  }

  // ---- queueing (drawn in flush(): opaque, then the see-through ones from far to near) ----
  add(geo, p, q, s, color, emit = 0, kind = "mesh") {
    const { M, N } = poseMatrix(p, q, s);
    const v = this.view, depth = v[2] * p[0] + v[6] * p[1] + v[10] * p[2] + v[14];
    this.queue.push({ geo, M, N, color, emit, depth, kind });
  }

  addPoints(xyz, color, size, minPx = 2) { if (xyz.length) this.pointsQ.push({ xyz: xyz instanceof Float32Array ? xyz : new Float32Array(xyz), color, size, minPx }); }

  // segs: [x, y, z, r, g, b, a] per vertex, pairs (LINES) or a strip.
  addLines(verts, strip = false, onTop = false) { if (verts.length) this.linesQ.push({ verts: verts instanceof Float32Array ? verts : new Float32Array(verts), strip, onTop }); }

  // A tube through the points [x, y, z, ...] of radius r (m), coloured per point by color(i) -> [r, g, b, a].
  addTube(pts, r, color, sides = 10) {
    const P = [];
    for (let i = 0; i < pts.length; i += 3) {  // (points closer than 0.1 mm add nothing and have no direction)
      const q = [pts[i], pts[i + 1], pts[i + 2]];
      if (!P.length || Math.hypot(q[0] - P[P.length - 1][0], q[1] - P[P.length - 1][1], q[2] - P[P.length - 1][2]) > 1e-4) P.push(q);
      P[P.length - 1].i = i / 3;
    }
    const n = P.length;
    if (n < 2) return;
    const V = new Float32Array(n * sides * 10), I = new Uint16Array((n - 1) * sides * 6);
    let N = null;
    for (let k = 0; k < n; k++) {
      const a = P[Math.max(0, k - 1)], b = P[Math.min(n - 1, k + 1)], t = v3.norm(v3.sub(b, a));
      if (!N) { N = v3.norm(v3.cross(t, Math.abs(t[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0])); }
      else { N = v3.norm(v3.sub(N, v3.scale(t, v3.dot(N, t)))); }  // carried along without twisting
      const B = v3.cross(t, N), c = color(P[k].i);
      for (let j = 0; j < sides; j++) {
        const th = (2 * Math.PI * j) / sides, d = v3.add(v3.scale(N, Math.cos(th)), v3.scale(B, Math.sin(th))), o = (k * sides + j) * 10;
        V[o] = P[k][0] + r * d[0]; V[o + 1] = P[k][1] + r * d[1]; V[o + 2] = P[k][2] + r * d[2];
        V[o + 3] = d[0]; V[o + 4] = d[1]; V[o + 5] = d[2];
        V[o + 6] = c[0]; V[o + 7] = c[1]; V[o + 8] = c[2]; V[o + 9] = c[3];
      }
    }
    let m = 0;
    for (let k = 0; k < n - 1; k++) for (let j = 0; j < sides; j++) {
      const a = k * sides + j, b = k * sides + ((j + 1) % sides), c2 = a + sides, d2 = b + sides;
      I[m++] = a; I[m++] = c2; I[m++] = b; I[m++] = b; I[m++] = c2; I[m++] = d2;
    }
    this.tubesQ.push({ V, I });
  }

  // The whole canvas cleared (before two views that share it are drawn).
  clear(bg) {
    const gl = this.gl;
    this.resize();
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  flush(bg) {
    const gl = this.gl, px = this.px || [0, 0, this.canvas.width, this.canvas.height];
    gl.viewport(px[0], px[1], px[2], px[3]);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(px[0], px[1], px[2], px[3]);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);
    this._cur = null;
    const opaque = this.queue.filter((d) => d.color[3] >= 0.999 && d.kind !== "blob");
    const clear = this.queue.filter((d) => d.color[3] < 0.999 || d.kind === "blob").sort((a, b) => a.depth - b.depth);
    this._floorPass();
    gl.depthMask(true);
    for (const d of opaque) this._draw(d);
    // blobs (shadows) lie on surfaces: drawn before the other see-through ones, without writing depth
    gl.depthMask(false);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(-2, -8);
    for (const d of clear) if (d.kind === "blob") this._draw(d);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    this._pointsPass();
    this._tubesPass();
    for (const d of clear) if (d.kind !== "blob") this._draw(d);
    this._linesPass(false);
    gl.disable(gl.DEPTH_TEST);
    this._linesPass(true);
    gl.depthMask(true);
    gl.disable(gl.SCISSOR_TEST);
    this.queue = []; this.pointsQ = []; this.linesQ = []; this.tubesQ = [];
  }

  _common(pr) {
    const gl = this.gl;
    gl.useProgram(pr.p);
    gl.uniformMatrix4fv(pr.u.uVP, false, this.vp);
    if (pr.u.uEye) gl.uniform3fv(pr.u.uEye, this.eye);
    if (pr.u.uFog) gl.uniform3fv(pr.u.uFog, this.fog);
    if (pr.u.uLight) gl.uniform3fv(pr.u.uLight, this.light);
  }

  _floorPass() {
    if (!this.floorBox) return;
    const gl = this.gl, pr = this.floor, f = this.floorBox;
    this._common(pr);
    gl.uniform3fv(pr.u.uBase, f.base); gl.uniform3fv(pr.u.uLine, f.line); gl.uniform3fv(pr.u.uMajor, f.major);
    const { M, N } = poseMatrix([f.cx, f.cy, 0], [1, 0, 0, 0], [f.half, f.half, 1]);
    gl.uniformMatrix4fv(pr.u.uM, false, M); gl.uniformMatrix3fv(pr.u.uN, false, N);
    gl.depthMask(true);
    gl.bindVertexArray(this.geo.quad.vao);
    gl.drawElements(gl.TRIANGLES, this.geo.quad.count, gl.UNSIGNED_SHORT, 0);
    this._cur = null;
  }

  _draw(d) {
    const gl = this.gl, pr = d.kind === "blob" ? this.blob : this.mesh;
    if (this._cur !== pr) { this._common(pr); this._cur = pr; }
    gl.uniformMatrix4fv(pr.u.uM, false, d.M);
    gl.uniformMatrix3fv(pr.u.uN, false, d.N);
    gl.uniform4fv(pr.u.uColor, d.color);
    if (pr.u.uEmit) gl.uniform1f(pr.u.uEmit, d.emit);
    gl.bindVertexArray(d.geo.vao);
    gl.drawElements(gl.TRIANGLES, d.geo.count, gl.UNSIGNED_SHORT, 0);
    this._cur = pr;
  }

  _pointsPass() {
    if (!this.pointsQ.length) return;
    const gl = this.gl, pr = this.points;
    this._common(pr); this._cur = null;
    gl.uniform1f(pr.u.uScale, this.pointScale);
    gl.bindVertexArray(this.dynVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dyn);
    gl.enableVertexAttribArray(0);
    for (const q of this.pointsQ) {
      gl.bufferData(gl.ARRAY_BUFFER, q.xyz, gl.STREAM_DRAW);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.uniform4fv(pr.u.uColor, q.color);
      gl.uniform1f(pr.u.uSize, q.size * 2);
      gl.uniform1f(pr.u.uMin, q.minPx * this.dpr);
      gl.drawArrays(gl.POINTS, 0, q.xyz.length / 3);
    }
  }

  _tubesPass() {
    if (!this.tubesQ.length) return;
    const gl = this.gl, pr = this.tube;
    this._common(pr); this._cur = null;
    gl.depthMask(true);
    gl.bindVertexArray(this.tubeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tubeBuf);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.tubeIdx);
    for (const loc of [0, 1, 2]) gl.enableVertexAttribArray(loc);
    for (const t of this.tubesQ) {
      gl.bufferData(gl.ARRAY_BUFFER, t.V, gl.STREAM_DRAW);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, t.I, gl.STREAM_DRAW);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);
      gl.drawElements(gl.TRIANGLES, t.I.length, gl.UNSIGNED_SHORT, 0);
    }
    gl.depthMask(false);
  }

  _linesPass(onTop) {
    const L = this.linesQ.filter((l) => l.onTop === onTop);
    if (!L.length) return;
    const gl = this.gl, pr = this.lines;
    this._common(pr); this._cur = null;
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(2);
    for (const l of L) {
      gl.bufferData(gl.ARRAY_BUFFER, l.verts, gl.STREAM_DRAW);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(l.strip ? gl.LINE_STRIP : gl.LINES, 0, l.verts.length / 7);
    }
  }
}
