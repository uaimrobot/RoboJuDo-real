// The player's side of the game (scripts/pingpong_game.py): draws the simulator's robot and ball, aims, throws, replays.
import { Renderer, v3 } from "./gl.js";
import { Kinematics } from "./fk.js";
import { Ball } from "./ball.js";

const $ = (id) => document.getElementById(id);
const canvas = $("c"), ONE = [1, 0, 0, 0];
const ORANGE = [1, 0.55, 0.15, 1], GREEN = [0.35, 0.85, 0.55], RED = [1, 0.42, 0.36], BLUE = [0.45, 0.7, 1];

const P = { kind: "throw", arc: "low", view: "me", speed: 4.8, z: 1.66, y: -0.23, top: 0, side: 0 };  // speed, height, y: like the real throws
const LOOK = [["table_top", [0.1, 0.27, 0.45, 1]], ["table_edge", [0.92, 0.94, 0.96, 1]], ["table_side", [0.92, 0.94, 0.96, 1]], ["table_centre", [0.92, 0.94, 0.96, 1]],
  ["table_net", [0.75, 0.8, 0.85, 0.35]], ["table_net_top", [0.95, 0.96, 0.97, 1]]];  // geom names that start so, in this colour
const RELEASE_X = { throw: 3.1, serve: 3.3 };
let model, kin, gl, ball, meshes = {};
let state = { ready: false, can_repeat: false };
let frames = [], head = null;  // the last seconds of simulator frames; the moment shown (a little behind the newest: smooth)
let shot = null;  // the ball on show: {id, t0, pts: [[t, x, y, z]], end, result, rec: frames of the throw}
let last = null;  // the last finished one, for the replay
let replay = null, mouse = null, target = [1.1, 0], charge = null, aimed = null, score = { back: 0, of: 0, n: 0 };

const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;

// ---- what the simulator says -------------------------------------------------------------------------------------------------
function connect() {
  const es = new EventSource("events");
  es.onmessage = (e) => on(JSON.parse(e.data));
  es.onopen = () => { if (!shot && !last) say("Your throw", "The robot is ready. Point at its side of the table and click.", ""); };
  es.onerror = () => { state.ready = false; buttons(); say("No connection", "The simulator does not answer. Is run_pingpong.py still running? Trying again…", "bad"); };
}

function on(m) {
  if (m.k === "f") {
    if (frames.length && m.t <= frames[frames.length - 1].t) return;
    m.cut = cut; cut = false;
    frames.push(m);
    if (frames.length > 200) frames.shift();
    if (shot) { if (!shot.done) shot.rec.push(m); if (m.b && !shot.end) shot.pts.push(...m.b); }
  } else if (m.k === "state") { state = m; buttons(); }
  else if (m.k === "launch") {
    shot = { id: m.id, t0: m.t, pts: [], hits: [], end: null, result: null, rec: frames.slice(-10), done: false };
    say(m.again ? "Same ball again" : "In play", "", "");
  } else if (m.k === "ball_end" && shot && shot.id === m.id) {
    const f = ball.fly(m.p, m.v, m.w, 1.6);
    shot.end = m.t;
    shot.pts.push(...f.pts.slice(1).filter((_, i) => i % 2).map((q) => [q[0] + m.t, q[1], q[2], q[3]]));
  } else if (m.k === "result") {
    if (shot && shot.id === m.id) { shot.result = m; last = shot; setTimeout((s) => { s.done = true; }, 900, shot); }
    show(m);
    buttons();
  } else if (m.k === "reset") {
    cut = true;
    if (shot && shot.rec) shot.done = true;
    if (m.fell) say("The robot fell", "It is back in its ready pose. In the lab, the operator would have stopped it.", "bad");
    else { shot = null; say("Robot reset", state.can_repeat ? "It stands at home, at rest." : "", ""); }
  }
}
let cut = false;

const HIT = { net: "It hit the ball into the net.", near: "It hit the ball onto its own side.", floor: "It hit the ball past your side of the table.", lost: "The ball did not come back to your side." };
const NOSWING = {
  busy: "It was still busy with the ball before.", not_seen: "Its cameras never saw enough of the ball to start.",
  serve: "It saw the ball, but had no swing for it. This one bounced on your side first, like a serve.",
  no_plan: "It saw the ball, but found no swing for it in time.",
};
const BAD = { net: "Your ball went into the net.", own: "Your ball stayed on your own side.", out: "Your ball missed the robot's side of the table.", body: "Your ball hit the robot without a bounce." };

function say(title, text, cls) { $("title").textContent = title; $("title").className = cls; $("text").textContent = text; $("nums").hidden = true; }

function show(r) {
  const T = { returned: ["Returned", "", "good"], hit: ["Hit, not returned", HIT[r.why], "bad"], missed: ["Swung and missed", "", "bad"],
    no_swing: ["No swing", NOSWING[r.why], "bad"], fell: ["The robot fell", "", "bad"], bad_throw: ["Not counted", BAD[r.why], ""] }[r.outcome];
  say(...T);
  if (r.off_mm !== undefined) {
    const late = Math.abs(r.late_ms) < 1 ? "on time" : `${Math.abs(r.late_ms)} ms ${r.late_ms > 0 ? "late" : "early"}`;
    $("nums").innerHTML = `<tr><td>Paddle from its plan</td><td>${r.off_mm} mm</td></tr><tr><td>Timing</td><td>${late}</td></tr>` +
      `<tr><td>Off to the side</td><td>${r.side_mm} mm</td></tr>`;
    $("nums").hidden = false;
  }
  score.n++;
  if (r.valid) { score.of++; if (r.outcome === "returned") score.back++; }
  $("score").textContent = score.of ? `Returned ${score.back} of ${score.of}` : "";
}

// ---- controls ----------------------------------------------------------------------------------------------------------------
function buttons() {
  $("again").disabled = !(state.ready && state.can_repeat);
  $("replay").disabled = !last;
}

function sync() {
  for (const k of ["speed", "z", "y", "top", "side"]) $(k).value = P[k];
  const lr = (v, a, b, u, n) => (Math.abs(v) < 0.005 ? "0" : `${Math.abs(v).toFixed(n)} ${u} ${v < 0 ? a : b}`);
  $("o-speed").textContent = `${P.speed.toFixed(1)} m/s`;
  $("o-z").textContent = `${P.z.toFixed(2)} m`;
  $("o-y").textContent = lr(P.y, "left", "right", "m", 2);
  $("o-top").textContent = lr(P.top, "back", "top", "rev/s", 0);
  $("o-side").textContent = lr(P.side, "left", "right", "rev/s", 0);
  for (const g of ["kind", "arc", "view"]) for (const b of $(g).children) b.setAttribute("aria-pressed", String(b.dataset.v === P[g]));
  aimed = null;
}

const set = (k, v) => { const e = $(k); P[k] = Math.max(+e.min, Math.min(+e.max, v)); sync(); };
for (const k of ["speed", "z", "y", "top", "side"]) $(k).addEventListener("input", (e) => { P[k] = +e.target.value; sync(); });
for (const g of ["kind", "arc", "view"]) $(g).addEventListener("click", (e) => {
  const v = e.target.dataset.v;
  if (!v) return;
  if (g === "kind" && v !== P.kind) { P.z = v === "serve" ? 1.2 : 1.66; P.speed = v === "serve" ? 5.2 : 4.8; target = v === "serve" ? [2.5, 0] : [1.1, 0]; mouse = null; }
  P[g] = v;
  sync();
});

async function post(what, body) {
  try {
    const r = await fetch(what, { method: "POST", body: body ? JSON.stringify(body) : "" });
    if (!r.ok) say("Not thrown", await r.text() || `The simulator refused (${r.status}).`, "bad");
  } catch { /* the event stream reports a lost connection */ }
}

function throwNow() {
  if (replay) return;
  const a = aim();
  if (!state.ready) return;
  state.ready = false;  // (until the simulator says so again)
  buttons();
  post("throw", { p: a.p, v: a.v, w: a.w });
}

function again() { if (state.ready && state.can_repeat) { replay = null; replayBar(); state.ready = false; buttons(); post("again"); } }

const CHARGE = { after: 180, time: 1300 };  // ms: a press shorter than `after` is a click
canvas.addEventListener("pointermove", (e) => { mouse = [e.clientX, e.clientY]; aimed = null; });
canvas.addEventListener("pointerdown", (e) => {
  if (e.button || replay || !state.ready) return;
  mouse = [e.clientX, e.clientY]; pick();
  canvas.setPointerCapture(e.pointerId);
  charge = performance.now();
});
canvas.addEventListener("pointerup", () => { if (charge !== null) { charging(); charge = null; throwNow(); } });
canvas.addEventListener("pointercancel", () => { charge = null; });
canvas.addEventListener("wheel", (e) => { e.preventDefault(); set("speed", P.speed - Math.sign(e.deltaY) * 0.1); }, { passive: false });
$("again").onclick = again;
$("reset").onclick = () => post("reset");
$("replay").onclick = () => startReplay();
$("close").onclick = () => { replay = null; replayBar(); };
$("play").onclick = () => { if (replay.t >= replay.t1) replay.t = replay.t0; replay.on = !replay.on; replayBar(); };
$("rate").onclick = () => { replay.rate = replay.rate === 1 ? 0.25 : 1; replayBar(); };
$("seek").oninput = (e) => { replay.t = replay.t0 + (+e.target.value) * (replay.t1 - replay.t0); replay.on = false; replayBar(); };
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase(), f = { a: () => set("y", P.y - 0.05), d: () => set("y", P.y + 0.05), w: () => set("z", P.z + 0.05), s: () => set("z", P.z - 0.05),
    r: () => { if (!e.repeat) again(); }, p: () => (replay ? $("close").onclick() : startReplay()), 1: () => { P.view = "me"; sync(); }, 2: () => { P.view = "side"; sync(); },
    3: () => { P.view = "robot"; sync(); }, escape: () => { charge = null; if (replay) $("close").onclick(); } }[k];
  if (f && model) f();
});

function charging() {  // the speed while the button is held
  const ms = performance.now() - charge - CHARGE.after;
  if (ms > 0) { const lo = +$("speed").min, hi = +$("speed").max; P.speed = Math.round(10 * (lo + (hi - lo) * Math.min(1, ms / CHARGE.time))) / 10; sync(); }
}

// ---- aiming ------------------------------------------------------------------------------------------------------------------
const hand = () => [RELEASE_X[P.kind], P.y, P.z];

function camera() {
  if (P.view === "side") return [[1.7, -4.3, 1.9], [1.6, 0, 0.8], 0.72];
  if (P.view === "robot") return [[-1.9, 0.75, 2.0], [1.7, 0, 0.8], 0.8];
  return [[RELEASE_X[P.kind] + 0.85, P.y - 0.28, 1.72], [0.7, P.y * 0.3, 0.9], 0.85];
}

function pick() {  // the table spot under the cursor
  if (!mouse) return;
  const [eye, at, fov] = camera(), f = v3.norm(v3.sub(at, eye)), r = v3.norm(v3.cross(f, [0, 0, 1])), u = v3.cross(r, f);
  const h = canvas.clientHeight, k = Math.tan(fov / 2) / (h / 2), sx = (mouse[0] - canvas.clientWidth / 2) * k, sy = (h / 2 - mouse[1]) * k;
  const d = v3.add(f, v3.add(v3.scale(r, sx), v3.scale(u, sy))), top = model.physics.table.h;
  if (d[2] > -0.02) return;
  const s = (top - eye[2]) / d[2], x = eye[0] + s * d[0], y = eye[1] + s * d[1];
  target = [Math.max(0.1, Math.min(RELEASE_X[P.kind] - 0.1, x)), Math.max(-1.3, Math.min(1.3, y))];
}

function aim() {
  if (aimed) return aimed;
  if (charge === null) pick();
  const p = hand(), a = ball.aim(p, target, P.speed, { top: P.top, side: P.side }, P.arc === "high");
  const f = ball.fly(p, a.v, a.w, 2, (s) => s.p[0] < 0.3 || (s.hits.length && s.hits[s.hits.length - 1].what === "floor"));
  const H = f.hits.map((h) => h.what), n = H.indexOf("near"), floor = H.indexOf("floor");
  const good = n >= 0 && (floor < 0 || n < floor) && H.slice(0, n).filter((h) => h === "far").length <= 1;
  let text = "lands on the robot's side";
  if (good && H[0] === "far") text = "serve: your side first, then the robot's";
  else if (H.includes("net") && !good) text = "into the net";
  else if (!a.ok && good) text = "too slow for that spot: lands before it";
  else if (!good) text = H[0] === "far" ? "stays on your side" : "misses the robot's side";
  aimed = { p, v: a.v, w: a.w, pts: f.pts, hits: f.hits, good, text };
  return aimed;
}

// ---- replay ------------------------------------------------------------------------------------------------------------------
function startReplay() {
  if (!last || last.rec.length < 2 || charge !== null) return;
  replay = { s: last, t0: last.rec[0].t, t1: last.rec[last.rec.length - 1].t, t: last.rec[0].t, on: true, rate: 0.25 };
  replayBar();
}
function replayBar() {
  $("replaybar").hidden = !replay; $("aim").hidden = !!replay;
  if (!replay) return;
  $("play").textContent = replay.on ? "Pause" : "Play";
  $("rate").textContent = replay.rate === 1 ? "Full speed" : "¼ speed";
}

// ---- drawing -----------------------------------------------------------------------------------------------------------------
function at(list, t) {  // the robot's pose at t
  if (!list.length) return null;
  let i = list.length - 1;
  while (i > 0 && list[i].t > t) i--;
  const a = list[i], b = list[i + 1];
  if (!b || b.cut || t <= a.t) return { q: a.q, tp: a.tp };
  const s = Math.min(1, (t - a.t) / (b.t - a.t));
  return { q: a.q.map((v, k) => v + s * (b.q[k] - v)), tp: a.tp };
}

function ballAt(s, t) {
  const p = s.pts;
  if (!p.length || t < p[0][0] || t > p[p.length - 1][0]) return null;
  let lo = 0, hi = p.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (p[m][0] <= t) lo = m; else hi = m; }
  const a = p[lo], b = p[hi], k = b[0] > a[0] ? (t - a[0]) / (b[0] - a[0]) : 0;
  return [1, 2, 3].map((i) => a[i] + k * (b[i] - a[i]));
}

function drawModel(q) {
  kin.compute(q);
  const { gpos, gquat } = kin;
  model.geoms.forEach((g, i) => {
    const p = [gpos[3 * i], gpos[3 * i + 1], gpos[3 * i + 2]], o = [gquat[4 * i], gquat[4 * i + 1], gquat[4 * i + 2], gquat[4 * i + 3]], z = g.size;
    if (g.type === 7) gl.add(meshes[g.mesh], p, o, [1, 1, 1], g.rgba);
    else if (g.type === 6) gl.add(gl.geo.box, p, o, z, g.rgba);
    else if (g.type === 5) gl.add(gl.geo.cylinder, p, o, [z[0], z[0], z[1]], g.rgba);
    else if (g.type === 4) gl.add(gl.geo.sphere, p, o, z, g.rgba);
    else if (g.type === 3) gl.add(gl.capsule(z[0], z[1]), p, o, [1, 1, 1], g.rgba);
    else if (g.type === 2) gl.add(gl.geo.sphere, p, o, [z[0], z[0], z[0]], g.rgba);
  });
}

const dot = (p, r, c, emit = 0.3) => gl.add(gl.geo.ball, p, ONE, [r, r, r], c, emit);
const ring = (p, r, c) => gl.add(gl.geo.cylinder, [p[0], p[1], model.physics.table.h + 0.004], ONE, [r, r, 0.002], c, 0.4);

function shadow(p) {
  const T = model.physics.table, on = Math.abs(p[0] - T.cx) < T.l / 2 && Math.abs(p[1] - T.cy) < T.w / 2 && p[2] > T.h;
  gl.add(gl.geo.quad, [p[0], p[1], on ? T.h + 0.003 : 0.003], ONE, [0.045, 0.045, 1], [0, 0, 0, 0.55], 0, "blob");
}

let prev = performance.now();
function draw(now) {
  requestAnimationFrame(draw);
  const dt = Math.min(0.1, (now - prev) / 1000);
  prev = now;
  if (frames.length) {  // the shown moment follows the newest frame 80 ms behind, without jumps
    const lead = frames[frames.length - 1].t - (head ?? -1e9);
    if (lead > 0.6 || lead < -0.2) head = frames[frames.length - 1].t - 0.08;
    else head = Math.min(frames[frames.length - 1].t, head + dt * (1 + Math.max(-0.5, Math.min(0.5, (lead - 0.08) * 4))));
  }
  let t = head, src = frames, s = shot;
  if (replay) {
    if (replay.on) { replay.t = Math.min(replay.t1, replay.t + dt * replay.rate); if (replay.t >= replay.t1) { replay.on = false; replayBar(); } }
    $("seek").value = (replay.t - replay.t0) / (replay.t1 - replay.t0);
    t = replay.t; src = replay.s.rec; s = replay.s;
  }
  if (charge !== null) charging();
  gl.setCamera(...camera());
  const pose = at(src, t);
  drawModel(pose ? pose.q : model.qpos0);
  if (pose) gl.add(gl.geo.quad, [pose.q[0], pose.q[1], 0.002], ONE, [0.42, 0.42, 1], [0, 0, 0, 0.5], 0, "blob");

  const b = s && ballAt(s, t), R = model.physics.r;
  if (b) {
    dot(b, R, ORANGE, 0.5); shadow(b);
    const tail = [];
    for (const q of s.pts) if (q[0] <= t && (replay || q[0] > t - 0.35)) tail.push(q[1], q[2], q[3]);
    gl.addTube(tail, 0.006, () => [1, 0.62, 0.25, 1], 6);
  }
  if (pose && pose.tp) dot(pose.tp, 0.03, [...GREEN, 0.55]);  // where it plans to hit now
  const r = replay && replay.s.result;
  if (r && r.plan_p) { dot(r.plan_p, 0.03, [...GREEN, 0.75]); if (t >= r.t_hit) dot(r.face_p, 0.03, [...BLUE, 0.9]); }

  if (!replay && state.ready && !b) {
    const a = aim(), c = a.good ? GREEN : RED, pts = [];
    a.pts.forEach((q, i) => { if (i % 4 === 0) pts.push(q[1], q[2], q[3]); });
    gl.addTube(pts, 0.005, () => [...c, 1], 6);
    a.hits.filter((h) => h.what === "near" || h.what === "far").slice(0, 2).forEach((h, i) => ring(h.p, i ? 0.03 : 0.05, [...c, 0.75]));
    dot(a.p, R, ORANGE, 0.5);
  }
  gl.flush(gl.fog);
  hud(b);
}

let hudKey = "";
function hud() {
  let text;
  if (replay) { const r = replay.s.result; text = ""; $("bar").firstElementChild.style.width = "0"; if (!r) return; }
  else if (state.ready) { const a = aim(); text = `${P.speed.toFixed(1)} m/s · ${a.text}`; }
  else text = shot && !shot.result ? "Ball in play" : "Wait for the robot…";
  const w = `${(100 * (P.speed - 2)) / 7}%`, k = text + w;
  if (k !== hudKey) { hudKey = k; $("aimtext").textContent = text; $("bar").firstElementChild.style.width = w; }
}

// ---- start -------------------------------------------------------------------------------------------------------------------
(async () => {
  try {
    gl = new Renderer(canvas);
    gl.fog = [0.1, 0.115, 0.135];
    gl.floorBox = { cx: 1.5, cy: 0, half: 30, base: [0.2, 0.22, 0.25], line: [0.25, 0.27, 0.3], major: [0.29, 0.32, 0.36] };
    model = await (await fetch("model.json")).json();
    ball = new Ball(model.physics);
    $("run").textContent = "Policy: " + model.settings.checkpoint.split("/").slice(-2).join("/").replace(/\.pt$/, "");
    $("run").title = model.settings.args.join(" ");
    kin = new Kinematics(model);
    for (const g of model.geoms) for (const [name, c] of LOOK) if (g.name.startsWith(name)) g.rgba = c;
    for (const k in model.meshes) meshes[k] = gl.triangles(new Float32Array(b64(model.meshes[k].v)), new Uint16Array(b64(model.meshes[k].f)));
    window.game = { P, ball, model, camera, aim, get state() { return state; }, get shot() { return shot; }, get last() { return last; }, get head() { return head; }, get frames() { return frames; },
      project: (p) => gl.project(p) };  // (for tests and the console)
    sync();
    connect();
    requestAnimationFrame(draw);
  } catch (e) { say("Cannot start", String(e.message || e), "bad"); console.error(e); }
})();
