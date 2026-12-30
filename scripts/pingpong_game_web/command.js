// The "Policy and command" panel: run_pingpong.py's command as text, with lists for its most used options. The lists and the text are two ways
// to change the same words; the simulator reads the folders (GET options), checks the command and starts itself again with it (POST run).
const $ = (id) => document.getElementById(id);
const HEAD = "python scripts/run_pingpong.py", FIRST_JOINT = ["right_shoulder_roll_joint", "-7"];
const DEFAULT = [["-c", "g1_pingpong_game"], ["--pose-body", "torso"], ["--log"]];  // "The game's default": the whole command, nothing else in it

export function split(text) {  // a command line's words, as a shell cuts them (quotes, \, a line's end after \)
  const out = [], s = text.replace(/\\\r?\n/g, " ");
  let w = null, q = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === q) q = null; else if (c === "\\" && q === '"' && /["\\$`]/.test(s[i + 1] ?? "")) w += s[++i]; else w += c; }
    else if (c === "'" || c === '"') { q = c; w ??= ""; }
    else if (/\s/.test(c)) { if (w !== null) out.push(w); w = null; }
    else if (c === "\\") { if (i + 1 >= s.length) throw new Error("it ends with a \\"); w = (w ?? "") + s[++i]; }
    else w = (w ?? "") + c;
  }
  if (q) throw new Error("a quote is not closed");
  if (w !== null) out.push(w);
  return out;
}
const quote = (w) => (/^[\w@%+=:,./-]+$/.test(w) ? w : `'${w.replace(/'/g, "'\\''")}'`);
const isFlag = (w) => /^--?[a-z]/i.test(w);

// a command as [flag, values...] groups
export function groups(words) {
  const i = words.findIndex((w) => /(^|\/)run_pingpong\.py$/.test(w)), g = [];
  for (const w of words.slice(i + 1)) {
    const m = w.match(/^(--[a-z-]+)=([^]*)$/);
    if (m) g.push([m[1], m[2]]); else if (isFlag(w) || !g.length) g.push([w]); else g[g.length - 1].push(w);
  }
  return g;
}
export const write = (g) => [HEAD, ...g.map((x) => x.map(quote).join(" "))].join(" \\\n  ");

export class CommandPanel {
  constructor(say) {
    this.say = say; this.g = []; this.o = null; this.starting = false; this.edited = false; this.wish = {};
    $("cmdbtn").disabled = false; $("cmdbtn").title = "";
    $("cmdbtn").onclick = () => this.open(!this.isOpen);
    $("noisebtn").addEventListener("click", () => this.open(false));
    $("cmdclose").onclick = () => this.open(false);
    $("ck").onchange = () => {
      if ($("ck").value) { this.set("--checkpoint", $("ck").value); this.matchAims(); } else this.g = DEFAULT.map((x) => [...x]);
      this.changed();
    };
    $("aimc").onchange = () => { this.wish.aim = !!$("aimc").value; this.set("--aim-correction", $("aimc").value); this.follow($("aimc").value); this.changed(); };
    $("aiml").onchange = () => { this.wish.late = !!$("aiml").value; this.set("--aim-late", $("aiml").value); this.changed(); };
    $("addjoint").onclick = () => { this.setJoints([...this.joints(), this.joints().some(([j]) => j === FIRST_JOINT[0]) ? [this.o.joints[0], "0"] : FIRST_JOINT]); };
    $("cmd").oninput = () => { this.edited = true; this.read(); };
    $("cmd").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); this.run(); } };
    $("cmdrun").onclick = () => this.run();
    $("cmdundo").onclick = () => this.running();
    setInterval(() => { if (this.isOpen && !document.hidden) this.load(); }, 3000);  // files come and go while you look
    this.ready = this.load();
  }

  get isOpen() { return !$("command").hidden; }
  open(on) {
    $("command").hidden = !on; $("cmdbtn").setAttribute("aria-expanded", String(on));
    if (on) { $("noise").hidden = true; $("noisebtn").setAttribute("aria-expanded", "false"); this.load(); }
  }

  async load() {
    let o;
    try { const r = await fetch("options"); if (!r.ok) return; o = await r.json(); } catch { return; }
    const first = !this.o, news = JSON.stringify(o) !== JSON.stringify(this.o);
    this.o = o;
    if (first) this.running(); else if (news) this.lists();
  }

  running() {  // the command this simulator was started with, and the noise set since
    this.g = groups([HEAD.split(" ")[1], ...this.o.args]);
    this.edited = false; this.addNoise(); this.wishes(); this.text(); this.lists(); this.tell("", "");
  }
  noise(m) { this.words = m.words; if (this.o && !this.edited && !this.starting) { this.addNoise(); this.text(); } }
  addNoise() {  // the settings of the noise panel are part of the command
    const w = this.words;
    if (w) this.set("--noise", ...(w.length === 1 && w[0] === "standard" ? [] : w));
  }
  wishes() { this.wish = { aim: !!this.get("--aim-correction"), late: !!this.get("--aim-late") }; }

  get(flag) { return this.g.filter((x) => x[0] === flag).pop()?.slice(1).join(" ") ?? ""; }
  set(flag, ...v) {  // no value: without the option
    const i = this.g.findIndex((x) => x[0] === flag), rest = this.g.filter((x) => x[0] !== flag);
    const near = flag.startsWith("--aim-") ? rest.findLastIndex((x) => x[0].startsWith("--aim-") || x[0] === "--checkpoint") + 1 : 0;  // (a new one: beside its kind)
    if (v.length && v[0] !== "") rest.splice(i < 0 ? near || rest.length : i, 0, [flag, ...v]);
    this.g = rest;
  }
  joints() { return this.g.filter((x) => x[0] === "--joint-correction").map((x) => { const [j, d] = (x[1] ?? "").split("="); return [j, d ?? ""]; }); }
  setJoints(L) {
    const i = this.g.findIndex((x) => x[0] === "--joint-correction"), rest = this.g.filter((x) => x[0] !== "--joint-correction");
    rest.splice(i < 0 ? rest.length : i, 0, ...L.map(([j, d]) => ["--joint-correction", `${j}=${d}`]));
    this.g = rest; this.changed();
  }

  model() { const c = this.get("--checkpoint"); return this.o.checkpoints.find((x) => x.path === c)?.model ?? (+(c.match(/(\d+)\.pt$/)?.[1] ?? NaN)); }
  file(kind, range, model = this.model()) {  // the newest sort first: aim_mlp2, aim_mlp, then the older tables (aim_corr)
    const rank = (x) => (/_mlp\d/.test(x.name) ? 0 : /_corr_/.test(x.name) ? 2 : 1);
    return this.o.aim.filter((x) => x.kind === kind && x.range === range && x.model === model).sort((a, b) => rank(a) - rank(b))[0]?.path ?? "";
  }
  matchAims() {  // another checkpoint: its own corrections, or none
    const range = this.get("--aim-range") || "inner", a = this.wish.aim ? this.file("aim", range) : "";
    this.set("--aim-correction", a);
    this.set("--aim-late", a && this.wish.late ? this.file("late", range) : "");
  }
  follow(path) {  // a correction holds for one range of aims; the late one goes with it
    const f = this.o.aim.find((x) => x.path === path), late = this.o.aim.find((x) => x.path === this.get("--aim-late"));
    if (f) this.set("--aim-range", f.range === "inner" ? "" : f.range);
    if (!f) this.set("--aim-late", "");
    else if (this.wish.late && !(late && late.range === f.range && late.model === f.model)) this.set("--aim-late", this.file("late", f.range, f.model));
  }

  changed() { this.edited = true; this.text(); this.lists(); this.tell("", ""); }
  text() { $("cmd").value = write(this.g); }
  read() {  // typed: the lists follow
    try { this.g = groups(split($("cmd").value)); this.wishes(); this.lists(); this.tell("", ""); } catch (e) { this.tell(`Not finished: ${e.message}.`, "bad"); }
  }
  tell(text, cls) { $("cmdsay").textContent = text || (this.edited ? "Not running yet. Running it starts the simulation again (about 10 seconds)." : "This command is running."); $("cmdsay").className = cls || "dim"; }

  fill(el, sections, value, missing) {
    const kids = [];
    for (const [name, L] of sections) {
      if (!L.length) continue;
      const box = name ? Object.assign(document.createElement("optgroup"), { label: name }) : null, os = L.map(([v, t]) => new Option(t, v));
      if (box) { box.append(...os); kids.push(box); } else kids.push(...os);
    }
    if (!sections.some(([, L]) => L.some(([v]) => v === value))) kids.unshift(new Option(`${value} (${missing})`, value));
    el.replaceChildren(...kids);
    el.value = value;
  }

  lists() {
    const { o } = this, n = this.model(), of = (x) => x.model === n;
    this.fill($("ck"), [["", [["", "The game's default"], ...o.checkpoints.map((x) => [x.path, x.ok ? x.name : `${x.name} (no params folder)`])]]], this.get("--checkpoint"), "typed");
    for (const [id, kind, flag] of [["aimc", "aim", "--aim-correction"], ["aiml", "late", "--aim-late"]]) {
      const L = o.aim.filter((x) => x.kind === kind), row = (x) => [x.path, x.name + (x.range === "inner" ? "" : ` (aims at the ${x.range} half)`)];
      this.fill($(id), [["", [["", "Off"]]], ["Made for this checkpoint", L.filter(of).map(row)], ["Made for other checkpoints", L.filter((x) => !of(x)).map(row)]], this.get(flag), "typed");
    }
    $("aiml").disabled = !this.get("--aim-correction") && !this.get("--aim-late");
    const J = this.joints();
    if ($("joints").contains(document.activeElement) && $("joints").children.length === J.length) return;  // (a number is being typed)
    $("joints").replaceChildren(...J.map(([joint, deg], i) => {
      const e = document.createElement("div"), s = document.createElement("select"), d = document.createElement("input"), u = document.createElement("span"), x = document.createElement("button");
      const put = () => { const L = this.joints(); L[i] = [s.value, d.value]; this.setJoints(L); };
      e.className = "joint"; u.textContent = "°"; x.textContent = "Remove"; s.ariaLabel = "Joint"; d.ariaLabel = "Degrees added to its reading";
      this.fill(s, [["", o.joints.map((j) => [j, j.replace(/_joint$/, "").replace(/_/g, " ")])]], joint, "not a joint");
      Object.assign(d, { type: "number", step: 0.5, min: -90, max: 90, value: deg });
      s.onchange = put; d.oninput = put;
      x.onclick = () => { x.blur(); this.setJoints(this.joints().filter((_, k) => k !== i)); };
      e.append(s, d, u, x);
      return e;
    }));
  }

  async run() {
    if (this.starting) return;
    const b = $("cmdrun");
    b.disabled = true;
    try {
      const r = await fetch("run", { method: "POST", body: JSON.stringify({ cmd: $("cmd").value }) });
      if (!r.ok) { this.tell(await r.text() || `Refused (${r.status}).`, "bad"); b.disabled = false; return; }
      this.starting = true;  // the page loads itself again when the new simulator answers
      this.tell("Starting the simulation with this command…", "good");
      this.say("Starting again…", "With your command. This takes about 10 seconds.", "");
    } catch { this.tell("The simulator does not answer.", "bad"); b.disabled = false; }
  }

  async back() {  // after a new start
    await this.ready;
    if (!this.o?.why) return;
    this.failed = true;
    this.open(true);
    this.tell(`That command could not start, so the one before it is running again.\n${this.o.why}`, "bad");
    this.say("Could not start", "The command before it is running again. The reason is in the command panel.", "bad");
  }
}
