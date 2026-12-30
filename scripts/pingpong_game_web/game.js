// The player's side of the game (scripts/pingpong_game.py): draws the simulator's robot and ball, aims, throws, replays.
import { Renderer, v3 } from "./gl.js";
import { Kinematics } from "./fk.js";
import { Ball } from "./ball.js";
import { NoisePanel } from "./noise.js";
import { Rally, REACH } from "./rally.js";
import { CommandPanel } from "./command.js";

const $ = (id) => document.getElementById(id);
const canvas = $("c"), ONE = [1, 0, 0, 0];
const ORANGE = [1, 0.55, 0.15, 1], GREEN = [0.35, 0.85, 0.55], RED = [1, 0.42, 0.36], BLUE = [0.45, 0.7, 1];

const P = { kind: "throw", arc: "low", view: "me", speed: 4.8, x: 3.1, y: -0.23, z: 1.66, top: 0, side: 0 };  // speed, height, y: like the real throws
const LOOK = [["table_top", [0.1, 0.27, 0.45, 1]], ["table_edge", [0.92, 0.94, 0.96, 1]], ["table_side", [0.92, 0.94, 0.96, 1]], ["table_centre", [0.92, 0.94, 0.96, 1]],
  ["table_net", [0.75, 0.8, 0.85, 0.35]], ["table_net_top", [0.95, 0.96, 0.97, 1]]];  // geom names that start so, in this colour
const START = { throw: { x: 3.1, y: -0.23, z: 1.66, speed: 4.8 }, serve: { x: 3.3, y: -0.23, z: 1.2, speed: 5.2 } };
// Each view: where the eyes are, and where they look (yaw 0 = along +x, pitch up; rad). Yours to turn and to walk.
const from = (eye, at, fov) => { const d = v3.norm(v3.sub(at, eye)); return { eye, yaw: Math.atan2(d[1], d[0]), pitch: Math.asin(d[2]), fov }; };
const VIEWS = () => ({ me: from([3.95, -0.51, 1.72], [0.7, -0.07, 0.9], 0.85), side: from([2.1, -4.6, 1.9], [2.0, 0, 0.8], 0.72), robot: from([-1.9, 0.75, 2.0], [1.7, 0, 0.8], 0.8) });
let views = VIEWS();
const ROBOT = [0, 0, 1];  // about its chest at home
// Places to stand in the "my eyes" view (left / right as you face the robot).
const RALLY_VIEW = () => from([5.3, 0, 1.95], [1.2, 0, 0.85], 0.85);  // further back: room for the paddle
const home = () => (rally?.on ? RALLY_VIEW() : VIEWS().me);
const SPOTS = { start: () => home(), left: () => from([3.1, -2.1, 1.7], [0.5, 0, 0.9], 0.85), right: () => from([3.1, 2.1, 1.7], [0.5, 0, 0.9], 0.85),
  net: () => from([1.82, -1.9, 1.5], [0.4, 0, 0.95], 0.85), close: () => from([1.5, -0.9, 1.45], ROBOT, 0.85), low: () => from([3.7, -0.5, 1.0], [0.3, 0, 1], 0.85),
  above: () => from([1.75, 0, 4.6], [1.6, 0, 0.76], 0.85), mine: () => { const m = JSON.parse(localStorage.getItem("my_spot")); return m && { ...m, fov: 0.85 }; } };
let follow = false;  // the eyes stay on the robot; a drag then circles it
let model, kin, gl, ball, noise, rally, command, meshes = {};
let state = { ready: false, can_repeat: false };
let frames = [], head = null;  // the last seconds of simulator frames; the moment shown (a little behind the newest: smooth)
let shot = null;  // the ball on show: {id, t0, pts: [[t, x, y, z]], end, result, rec: frames of the throw}
let last = null;  // the last finished one, for the replay
let replay = null, mouse = null, drag = null, target = [1.1, 0], charge = null, aimed = null, score = { back: 0, of: 0, n: 0 };

const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;

// ---- what the simulator says -------------------------------------------------------------------------------------------------
function connect() {
  const es = new EventSource("events");
  es.onmessage = (e) => on(JSON.parse(e.data));
  es.onopen = () => { if (!shot && !last && !command?.failed) say("Your throw", "The robot is ready. Point at its side of the table and click.", ""); };
  es.onerror = () => {
    state.ready = false; buttons();
    if (es.readyState === 2) setTimeout(connect, 1500);  // (a port forwarder's answer in the simulator's place ends the stream)
    if (command?.starting) return;
    say("No connection", "The simulator does not answer. Is run_pingpong.py still running? Trying again…", "bad");
  };
}

let boot = null;
const KEEP = "game_keep";  // over a new start of the simulator: your settings of the ball and the rally
function newStart() {
  sessionStorage.setItem(KEEP, JSON.stringify({ P, rally: rally.mode, reach: rally.reach, views }));
  location.reload();
}
function comeBack() {
  const k = JSON.parse(sessionStorage.getItem(KEEP) || "null");
  sessionStorage.removeItem(KEEP);
  if (!k) return;
  rally.reach = k.reach;
  if (k.rally !== "off") setRally(k.rally);
  Object.assign(P, k.P); views = k.views;
  command?.back();
}

function on(m) {
  if (m.k === "f") {
    if (frames.length && m.t <= frames[frames.length - 1].t) return;
    m.cut = cut; cut = false;
    frames.push(m);
    if (frames.length > 200) frames.shift();
    if (shot) { if (!shot.done) shot.rec.push(m); if (m.b && !shot.end) shot.pts.push(...m.b); if (m.s) shot.seen.push(...m.s); }
  } else if (m.k === "state") {
    if (m.boot && boot && m.boot !== boot) return newStart();  // another start of the simulator: perhaps another robot policy
    boot = m.boot; state = m; mount(m.mount); buttons(); }
  else if (m.k === "noise") { noise?.on(m); command?.noise(m); }
  else if (m.k === "launch") {
    shot = { id: m.id, t0: m.t, pts: [], seen: [], mount: m.mount, hits: [], end: null, result: null, rec: frames.slice(-10), done: false };
    if (m.rally > 1) rally.launched(shot);
    else { rally.start(); say(m.again ? "Same ball again" : "In play", "", ""); }
  } else if (m.k === "hit" && shot && shot.id === m.id) rally.robotHit(m); else if (m.k === "ball_end" && shot && shot.id === m.id) {
    const f = ball.fly(m.p, m.v, m.w, 1.6);
    shot.end = m.t;
    shot.pts.push(...f.pts.slice(1).filter((_, i) => i % 2).map((q) => [q[0] + m.t, q[1], q[2], q[3]]));
  } else if (m.k === "result") {
    if (shot && shot.id === m.id) { shot.result = m; last = shot; setTimeout((s) => { s.done = true; }, 900, shot); }
    show(m);
    rally.result(m);
    if (rally.on && rally.strokes) say(`Rally: ${rally.strokes}`, "", "good");
    buttons();
  } else if (m.k === "reset") {
    cut = true;
    if (m.fell) rally.end("robot"); else rally.stop();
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

function mount(m) { if (m) Object.assign(model.bodies[m.body], { pos: m.pos, quat: m.quat }); }  // how the paddle sits on the wrist now

function say(title, text, cls) { $("title").textContent = title; $("title").className = cls; $("text").textContent = text; $("nums").hidden = true; $("drew").hidden = true; }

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
  noise?.drew(r);
  score.n++;
  if (r.valid) { score.of++; if (r.outcome === "returned") score.back++; }
  $("score").textContent = score.of ? `Returned ${score.back} of ${score.of}` : "";
}

const canThrow = () => state.ready && !rally.busy;
let nextBall = 0;  // Auto: when the next rally starts by itself

function rallyOver(who, n) {
  const title = $("title").textContent, best = `Rally: ${n} hits over the net${rally.best > n ? ` (best ${rally.best})` : ", your best"}.`.replace("1 hits", "1 hit");
  if (who === "you") say("You missed", best, "bad");
  else if (who === "lost") say("Rally stopped", "Your hit came too late for the simulator. " + best, "bad");
  else $("text").textContent = `${$("text").textContent || title + "."} ${best}`;
  nextBall = performance.now() + 2000;
}

function setRally(v) {
  rally.mode = v; rally.stop();
  views.me = home(); P.view = "me"; nextBall = performance.now() + 1000;
  if (v !== "off" && P.arc === "high") P.arc = "low";
  say(v === "off" ? "Your throw" : v === "me" ? "Rally: you and the robot" : "Rally: automatic", v === "off" ? "Point at its side of the table and click."
    : v === "me" ? "Click to throw the first ball. Then move the mouse so that your paddle meets the ball. Move it sideways to steer, up for a faster ball."
      : "The page throws and hits the ball back for you.", "");
  sync(); rallyButtons();
}
function rallyButtons() {
  for (const b of $("rally").children) b.setAttribute("aria-pressed", String(b.dataset.v === rally.mode));
  for (const b of $("reach").children) b.setAttribute("aria-pressed", String(b.dataset.v === rally.reach));
  $("reachrow").hidden = rally.mode !== "me";
}
$("rally").onclick = (e) => { if (e.target.dataset.v) setRally(e.target.dataset.v); };
$("reach").onclick = (e) => { if (e.target.dataset.v) { rally.reach = e.target.dataset.v; rallyButtons(); } };
setInterval(() => { if (rally?.on) rally.ping(); }, 2000);

// ---- controls ----------------------------------------------------------------------------------------------------------------
function buttons() {
  $("again").disabled = !(state.ready && state.can_repeat);
  $("replay").disabled = !last;
}

function sync() {
  for (const k of ["speed", "x", "y", "z", "top", "side"]) $(k).value = P[k];
  const lr = (v, a, b, u, n) => (Math.abs(v) < 0.005 ? "0" : `${Math.abs(v).toFixed(n)} ${u} ${v < 0 ? a : b}`);
  $("o-speed").textContent = `${P.speed.toFixed(1)} m/s`;
  $("o-z").textContent = `${P.z.toFixed(2)} m`;
  $("o-x").textContent = lr(P.x - 3.19, "over table", "behind table", "m", 2);
  $("o-y").textContent = lr(P.y, "left", "right", "m", 2);
  $("o-top").textContent = lr(P.top, "back", "top", "rev/s", 0);
  $("o-side").textContent = lr(P.side, "left", "right", "rev/s", 0);
  for (const g of ["kind", "arc", "view"]) for (const b of $(g).children) b.setAttribute("aria-pressed", String(b.dataset.v === P[g]));
  aimed = null;
}

const set = (k, v) => { const e = $(k); P[k] = Math.max(+e.min, Math.min(+e.max, v)); sync(); };
for (const k of ["speed", "x", "y", "z", "top", "side"]) $(k).addEventListener("input", (e) => { P[k] = +e.target.value; sync(); });
for (const g of ["kind", "arc", "view"]) $(g).addEventListener("click", (e) => {
  const v = e.target.dataset.v;
  if (!v) return;
  if (g === "kind" && v !== P.kind) { Object.assign(P, START[v]); target = v === "serve" ? [2.5, 0] : [1.1, 0]; mouse = null; }
  P[g] = v;
  sync();
});

async function post(what, body) {
  try {
    const r = await fetch(what, { method: "POST", body: body ? JSON.stringify(body) : "" });
    if (!r.ok) say(what === "noise" ? "Not changed" : "Not thrown", await r.text() || `The simulator refused (${r.status}).`, "bad");
  } catch { /* the event stream reports a lost connection */ }
}

function throwNow() {
  if (replay) return;
  const a = aim();
  if (!canThrow()) return;
  state.ready = false;  // (until the simulator says so again)
  buttons();
  post("throw", { p: a.p, v: a.v, w: a.w, rally: rally.on });
}

function again() { if (canThrow() && state.can_repeat) { replay = null; replayBar(); state.ready = false; buttons(); post("again", { luck: $("luck").checked, rally: rally.on }); } }

const CHARGE = { after: 180, time: 1300 };  // ms: a press shorter than `after` is a click
// What a press does depends on where it is: the ball: move it; the table: throw; anywhere else (or the right button): turn the eyes.
const playing = () => rally?.mode === "me" && !replay && (rally.busy || (shot && !shot.result));  // the cursor is the paddle
const over = () => {
  if (!mouse || !model) return "look";
  if (!replay && canThrow()) {
    const h = gl.project(hand()), r = (model.physics.r * canvas.clientHeight) / (2 * Math.tan(camera()[2] / 2)) / Math.max(0.1, v3.dot(v3.sub(hand(), camera()[0]), axes().f));
    if (h && Math.hypot(h[0] - mouse[0], h[1] - mouse[1]) < r + 8) return "ball";
    if (spot()) return "table";
  }
  return "look";
};
const cursor = () => { canvas.style.cursor = drag ? "grabbing" : playing() ? "none" : { ball: "grab", table: "crosshair", look: "move" }[over()]; };

canvas.addEventListener("pointermove", (e) => {
  const was = mouse;
  mouse = [e.clientX, e.clientY]; aimed = null;
  if (drag && was) {
    const dx = mouse[0] - was[0], dy = mouse[1] - was[1], V = views[P.view];
    if (drag === "look") {
      const k = V.fov / canvas.clientHeight;  // the scene follows the hand, as in a map
      if (follow) { circle(dx * -0.005, dy * 0.005); cursor(); return; }
      V.yaw += dx * k; V.pitch = Math.max(-1.5, Math.min(1.5, V.pitch + dy * k));
    } else if (drag === "slide") {
      const { r, u } = axes(), k = (2.5 * Math.tan(V.fov / 2)) / (canvas.clientHeight / 2);
      go(v3.add(v3.scale(r, -dx * k), v3.scale(u, dy * k)));
    } else {  // the ball: in the plane that faces the eyes, at its own distance
      const { f, r, u } = axes(), d = v3.dot(v3.sub(hand(), V.eye), f), k = (d * Math.tan(V.fov / 2)) / (canvas.clientHeight / 2);
      moveBall(v3.add(drag.at, v3.add(v3.scale(r, dx * k), v3.scale(u, -dy * k))));
    }
  }
  cursor();
});
// The eyes' place, kept inside the room; with `follow` they turn back to the robot and stay 0.6 m off it.
const ROOM = [[-8, 10], [-7, 7], [0.2, 6]];
function go(step) {
  const V = views[P.view], q = V.eye.map((x, i) => Math.max(ROOM[i][0], Math.min(ROOM[i][1], x + step[i])));
  aimed = null;
  if (follow && Math.hypot(...v3.sub(q, ROBOT)) < 0.6) return;
  V.eye = q;
  if (follow) Object.assign(V, from(q, ROBOT, V.fov));
}
function circle(da, de) {  // around the robot: sideways, and up / down
  const V = views[P.view], d = v3.sub(V.eye, ROBOT), n = Math.max(0.6, Math.hypot(...d)), a = Math.atan2(d[1], d[0]) + da;
  const e = Math.max(-0.5, Math.min(1.5, Math.asin(d[2] / Math.hypot(...d)) + de)), c = n * Math.cos(e);
  go(v3.sub(v3.add(ROBOT, [c * Math.cos(a), c * Math.sin(a), n * Math.sin(e)]), V.eye));
}
function moveBall(q) {  // q: where the hand is; the ball stays inside the sliders' limits meanwhile
  if (drag) drag.at = q;
  ["x", "y", "z"].forEach((k, i) => { P[k] = Math.max(+$(k).min, Math.min(+$(k).max, q[i])); });
  sync();
}
canvas.addEventListener("pointerdown", (e) => {
  if (drag || charge !== null || e.button > 2 || !model) return;
  mouse = [e.clientX, e.clientY];
  const what = e.shiftKey || e.button === 1 ? "slide" : e.button ? "look" : over();
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  if (document.activeElement) document.activeElement.blur();
  if (what === "table") { pick(); charge = performance.now(); } else drag = what === "ball" ? { at: hand() } : what;
  cursor();
});
const release = (thrown) => { if (charge !== null && thrown) { charging(); charge = null; throwNow(); } charge = null; drag = null; cursor(); };
canvas.addEventListener("pointerup", () => release(true));
canvas.addEventListener("pointercancel", () => release(false));
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const n = -Math.sign(e.deltaY || e.deltaX);
  if (drag && drag.at) moveBall(v3.add(drag.at, v3.scale(axes().f, 0.05 * n)));  // nearer / farther
  else if (!drag) go(v3.scale(axes().f, 0.2 * n));
}, { passive: false });
$("again").onclick = again;
$("ballhome").onclick = () => { const { x, y, z } = START[P.kind]; Object.assign(P, { x, y, z }); sync(); };
$("home").onclick = () => { $("follow").checked = follow = false; views[P.view] = P.view === "me" ? home() : VIEWS()[P.view]; aimed = null; };
$("spots").onclick = (e) => {
  const at = SPOTS[e.target.dataset.s], V = at && at();
  if (!V) return;
  P.view = "me"; views.me = V; if (follow) go([0, 0, 0]);
  sync();
};
$("save").onclick = () => { const { eye, yaw, pitch } = views[P.view]; localStorage.setItem("my_spot", JSON.stringify({ eye, yaw, pitch })); $("spots").lastElementChild.disabled = false; };
$("spots").lastElementChild.disabled = !localStorage.getItem("my_spot");
$("follow").onchange = (e) => { follow = e.target.checked; if (follow) go([0, 0, 0]); };
$("reset").onclick = () => post("reset");
$("replay").onclick = () => startReplay();
$("close").onclick = () => { replay = null; replayBar(); };
$("play").onclick = () => { if (replay.t >= replay.t1) replay.t = replay.t0; replay.on = !replay.on; replayBar(); };
$("rate").onclick = () => { replay.rate = replay.rate === 1 ? 0.25 : 1; replayBar(); };
$("seek").oninput = (e) => { replay.t = replay.t0 + (+e.target.value) * (replay.t1 - replay.t0); replay.on = false; replayBar(); };
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("textarea, select, input[type=number]")) return;
  const k = e.key.toLowerCase(), f = { r: () => { if (!e.repeat) again(); }, p: () => (replay ? $("close").onclick() : startReplay()), 1: () => { P.view = "me"; sync(); }, 2: () => { P.view = "side"; sync(); },
    3: () => { P.view = "robot"; sync(); }, escape: () => { charge = null; if (replay) $("close").onclick(); } }[k];
  if (!model) return;
  if (f) f();
  else if (k in WALK && !(e.target.type === "range" && k.startsWith("arrow"))) { held.add(k); e.preventDefault(); }
});
const WALK = { w: [1, 0, 0], arrowup: [1, 0, 0], s: [-1, 0, 0], arrowdown: [-1, 0, 0], a: [0, -1, 0], arrowleft: [0, -1, 0], d: [0, 1, 0], arrowright: [0, 1, 0], e: [0, 0, 1], q: [0, 0, -1] };
const held = new Set();
let fast = false;
for (const t of ["keydown", "keyup"]) addEventListener(t, (e) => { fast = e.shiftKey; });
addEventListener("keyup", (e) => held.delete(e.key.toLowerCase()));
addEventListener("blur", () => held.clear());
function walk(dt) {  // forward / right as the eyes look (level), and up
  if (!held.size) return;
  const { yaw } = views[P.view], c = Math.cos(yaw), n = Math.sin(yaw), m = [0, 0, 0];
  for (const k of held) { const [f, r, u] = WALK[k]; m[0] += f * c + r * n; m[1] += f * n - r * c; m[2] += u; }
  go(v3.scale(m, (fast ? 4 : 1.5) * dt));
}

function charging() {  // the speed while the button is held
  const ms = performance.now() - charge - CHARGE.after;
  if (ms > 0) { const lo = +$("speed").min, hi = +$("speed").max; P.speed = Math.round(10 * (lo + (hi - lo) * Math.min(1, ms / CHARGE.time))) / 10; sync(); }
}

// ---- aiming ------------------------------------------------------------------------------------------------------------------
const hand = () => [P.x, P.y, P.z];

function axes() {  // the way the eyes look: forward, right, up
  const { yaw, pitch } = views[P.view], c = Math.cos(pitch), f = [c * Math.cos(yaw), c * Math.sin(yaw), Math.sin(pitch)], r = [Math.sin(yaw), -Math.cos(yaw), 0];
  return { f, r, u: v3.cross(r, f) };
}

function camera() { const V = views[P.view]; return [V.eye, v3.add(V.eye, axes().f), V.fov]; }

function ray() {  // from the eyes through the cursor
  const { f, r, u } = axes(), [eye, , fov] = camera();
  const h = canvas.clientHeight, k = Math.tan(fov / 2) / (h / 2), sx = (mouse[0] - canvas.clientWidth / 2) * k, sy = (h / 2 - mouse[1]) * k;
  return [eye, v3.add(f, v3.add(v3.scale(r, sx), v3.scale(u, sy)))];
}

function spot() {  // where the cursor points on the table (or just beside it), or null
  if (!mouse) return null;
  const [eye, d] = ray(), T = model.physics.table, s = (T.h - eye[2]) / d[2];
  if (!(s > 0)) return null;
  const x = eye[0] + s * d[0], y = eye[1] + s * d[1];
  return Math.abs(x - T.cx) < T.l / 2 + 0.15 && Math.abs(y - T.cy) < T.w / 2 + 0.15 ? [x, y] : null;
}

function pick() { const q = drag ? null : spot(); if (q) target = q; }  // (off the table: the last spot stays)

function aim() {
  if (aimed) return aimed;
  if (charge === null) pick();
  const p = hand(), goal = [Math.min(target[0], P.x - 0.1), target[1]], a = ball.aim(p, goal, P.speed, { top: P.top, side: P.side }, P.arc === "high");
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
  if (!last || last.rec.length < 2 || charge !== null || rally.busy) return;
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

function myPaddle(t) {  // the player's paddle, its face toward the robot; a short push when it hits
  const [x, y, z] = rally.pos, k = rally.swing >= 0 ? Math.sin((Math.PI * rally.swing) / 0.3) : 0, X = x + 0.02 - 0.1 * k, a = -0.12 - 0.5 * k, c = Math.cos(a / 2), n = Math.sin(a / 2);
  const Q = [c, 0, n, 0], tilt = (v) => [X + Math.cos(a) * v[0] + Math.sin(a) * v[2], y + v[1], z - Math.sin(a) * v[0] + Math.cos(a) * v[2]], h = Math.SQRT1_2;
  const face = [h * (c - n), 0, h * (c + n), 0];  // the cylinder's axis turned to x, then tilted
  gl.add(gl.geo.cylinder, tilt([0, 0, 0]), face, [0.078, 0.078, 0.005], [0.95, 0.2, 0.16, 1], 0.45);
  gl.add(gl.geo.box, tilt([0, 0, -0.12]), Q, [0.011, 0.014, 0.05], [0.8, 0.65, 0.45, 1], 0.4);
  const m = rally.fl && !rally.fl.dead && rally.fl.good && rally.fl.meet;
  if (m && rally.mode === "me") {  // where to be: a ring that shows the paddle's reach, green when it is reached
    const r = REACH[rally.reach], ok = Math.hypot(y - m.p[1], z - m.p[2]) <= r, pts = [];
    for (let i = 0; i <= 32; i++) pts.push(m.p[0], m.p[1] + r * Math.cos(i * Math.PI / 16), m.p[2] + r * Math.sin(i * Math.PI / 16));
    if (rally.reach !== "real" || ok) gl.addTube(pts, 0.004, () => [...(ok ? GREEN : ORANGE.slice(0, 3)), 1], 6);
  }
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
  walk(dt);
  if (head !== null) rally.update(head, dt, mouse && !drag ? ray() : null);
  if (rally.mode === "auto" && !replay && charge === null && !drag && canThrow() && now > nextBall) throwNow();
  gl.setCamera(...camera());
  mount(replay ? replay.s.mount : state.mount);
  const pose = at(src, t);
  drawModel(pose ? pose.q : model.qpos0);
  if (pose) gl.add(gl.geo.quad, [pose.q[0], pose.q[1], 0.002], ONE, [0.42, 0.42, 1], [0, 0, 0, 0.5], 0, "blob");

  let b = s && ballAt(s, t);
  const R = model.physics.r, mine = replay ? undefined : rally.ball(t, (tb) => shot && ballAt(shot, tb));
  if (mine !== undefined) b = mine;
  if (b) {
    dot(b, R, ORANGE, 0.5); shadow(b);
    const tail = mine !== undefined ? rally.tail(t) : [];
    if (mine === undefined) for (const q of s.pts) if (q[0] <= t && (replay || q[0] > t - 0.35)) tail.push(q[1], q[2], q[3]);
    gl.addTube(tail, 0.006, () => [1, 0.62, 0.25, 1], 6);
  }
  if (s && $("seen").checked) for (const q of s.seen) if (q[0] <= t && (replay || q[0] > t - 0.7)) gl.add(gl.geo.ball, q.slice(1), ONE, [0.009, 0.009, 0.009], [0.85, 0.9, 1, 1], 0.6);
  if (pose && pose.tp) dot(pose.tp, 0.03, [...GREEN, 0.55]);  // where it plans to hit now
  const r = replay && replay.s.result;
  if (r && r.plan_p) { dot(r.plan_p, 0.03, [...GREEN, 0.75]); if (t >= r.t_hit) dot(r.face_p, 0.03, [...BLUE, 0.9]); }

  if (rally.on && !replay) myPaddle(t);
  if (!replay && canThrow() && !b) {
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
  else if (canThrow()) { const a = aim(); text = `${P.speed.toFixed(1)} m/s · ${a.text}`; }
  else if (rally.on && rally.strokes) text = `Rally: ${rally.strokes}${rally.best ? ` · best ${rally.best}` : ""}`;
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
    if (model.noise) noise = new NoisePanel(model.noise, post, (v) => {  // the aiming line knows the settings, not the random part
      const f = model.physics, o = model.flight0 ??= { d: f.k_drag, m: f.k_magnus };
      f.table.e = v.table_e[0]; f.table.mu = v.table_mu[0]; f.k_drag = o.d * v.air_drag[0]; f.k_magnus = o.m * v.spin_curve[0]; aimed = null;
    });
    rally = new Rally({ physics: model.physics, post, over: rallyOver, settings: () => ({ speed: P.speed, top: P.top, side: P.side, high: P.arc === "high" }) });
    rallyButtons();
    if (model.command) command = new CommandPanel(say);
    kin = new Kinematics(model);
    for (const g of model.geoms) for (const [name, c] of LOOK) if (g.name.startsWith(name)) g.rgba = c;
    for (const k in model.meshes) meshes[k] = gl.triangles(new Float32Array(b64(model.meshes[k].v)), new Uint16Array(b64(model.meshes[k].f)));
    window.game = { P, noise, rally, command, get views() { return views; }, hand, ball, model, camera, aim, get state() { return state; }, get shot() { return shot; }, get last() { return last; }, get head() { return head; }, get frames() { return frames; },
      project: (p) => gl.project(p) };  // (for tests and the console)
    comeBack();
    sync();
    connect();
    requestAnimationFrame(draw);
  } catch (e) { say("Cannot start", String(e.message || e), "bad"); console.error(e); }
})();
