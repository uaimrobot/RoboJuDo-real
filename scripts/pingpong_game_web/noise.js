// The "Real-life noise" panel: the settings of scripts/pingpong_noise.py, changed while you play. The simulator holds them; this shows them.
const $ = (id) => document.getElementById(id);
const ABOUT = { off: "A perfect world: exact cameras, no delays.", standard: "The game as it was: the lab's camera dots, nothing else.",
  real: "As in the lab on 29 December: about 1 in 4 of the real throws comes back.", hard: "Worse than the lab.", custom: "Your own settings." };
const NAMES = { off: "Off", standard: "Standard", real: "Real", hard: "Hard", custom: "My own" };

export class NoisePanel {
  constructor(desc, post, onChange) {
    this.desc = desc; this.post = post; this.onChange = onChange; this.rows = {}; this.values = desc.presets.standard; this.wait = {};
    this.par = Object.fromEntries(desc.params.map((p) => [p.key, p]));
    const groups = {};
    for (const p of desc.params) {
      const g = groups[p.group] ??= this.group(p.group);
      const e = document.createElement("div");
      e.className = "set";
      e.innerHTML = "<b></b><output></output><input type=range><input type=range><small></small>";
      const [name, out, val, spread, tip] = e.children;
      name.textContent = p.label; tip.textContent = p.tip;
      Object.assign(val, { min: p.min, max: p.max, step: p.step, ariaLabel: p.label });
      Object.assign(spread, { min: 0, max: p.spread_max || 1, step: p.step, ariaLabel: `${p.label}: random part`, title: "Random part (±), new for every throw" });
      if (!p.spread_max) spread.style.visibility = "hidden";
      const moved = () => { this.values = { ...this.values, [p.key]: [+val.value, p.spread_max ? +spread.value : 0] }; this.show(null); this.send(p.key); };
      val.oninput = spread.oninput = moved;
      g.box.append(e);
      g.keys.push(p.key);
      this.rows[p.key] = { e, out, val, spread };
    }
    this.groups = groups;
    $("noisebtn").disabled = false; $("noisebtn").title = "";
    const open = (on) => { $("noise").hidden = !on; $("noisebtn").setAttribute("aria-expanded", String(on)); };
    $("noisebtn").onclick = () => open($("noise").hidden);
    $("noiseclose").onclick = () => open(false);
    $("presets").onclick = (e) => {
      const n = e.target.dataset.p;
      if (n === "mine") { const v = this.mine(); if (v) this.post("noise", { set: v }); } else if (n) this.post("noise", { preset: n });
    };
    $("mine").onclick = () => { localStorage.setItem("my_noise", JSON.stringify(this.values)); this.show(this.preset); };
    this.show("standard");
  }

  group(name) {
    const d = document.createElement("details"), s = document.createElement("summary"), n = document.createElement("span");
    s.append(name, n); d.append(s); $("sets").append(d);
    return { box: d, note: n, keys: [] };
  }

  mine() {  // the saved settings, those this version knows
    try { const v = JSON.parse(localStorage.getItem("my_noise")); return v && Object.fromEntries(Object.entries(v).filter(([k]) => this.par[k])); } catch { return null; }
  }

  send(key) { this.wait[key] = this.values[key]; clearTimeout(this.timer); this.timer = setTimeout(() => { const set = this.wait; this.wait = {}; this.post("noise", { set }); }, 150); }

  on(m) {  // the simulator's settings (not over a slider that is being moved)
    this.values = { ...m.values, ...this.wait };
    this.show(Object.keys(this.wait).length ? null : m.preset);
  }

  num(p, x) { const n = p.step >= 1 ? 0 : p.step >= 0.1 ? 1 : p.step >= 0.01 ? 2 : 3, m = Math.abs(x - +x.toFixed(n)) > 1e-9 && n < 3 ? n + 1 : n; return x.toFixed(m); }

  text(key, [v, s]) { const p = this.par[key]; return `${this.num(p, v)}${s ? ` ± ${this.num(p, s)}` : ""}${p.unit ? (p.unit === "°" ? "" : " ") + p.unit : ""}`; }

  show(preset) {
    this.preset = preset;
    const off = this.desc.presets.off;
    for (const [k, r] of Object.entries(this.rows)) {
      const v = this.values[k];
      if (document.activeElement !== r.val || +r.val.value !== v[0]) r.val.value = v[0];
      r.spread.value = v[1];
      r.out.textContent = this.text(k, v);
      r.e.classList.toggle("on", v[0] !== off[k][0] || v[1] !== off[k][1]);
    }
    for (const g of Object.values(this.groups)) { const n = g.keys.filter((k) => this.rows[k].e.classList.contains("on")).length; g.note.textContent = n ? `${n} on` : ""; }
    const saved = this.mine(), mine = saved && Object.entries(this.values).every(([k, v]) => saved[k] && saved[k][0] === v[0] && saved[k][1] === v[1]);
    for (const b of $("presets").children) b.setAttribute("aria-pressed", String(b.dataset.p === preset || (b.dataset.p === "mine" && !preset && !!mine)));
    $("presets").lastElementChild.disabled = !saved;
    $("about").textContent = ABOUT[preset ?? "custom"];
    $("noisebtn").textContent = `${NAMES[preset ?? "custom"]}…`;
    this.onChange(this.values);
  }

  drew(r) {  // the numbers a throw got
    const d = Object.entries(r.drawn || {});
    $("drew").hidden = !d.length && !r.froze;
    const t = $("drew").lastElementChild;
    t.replaceChildren(...[...d.map(([k, v]) => [this.par[k].label, this.text(k, [v, 0])]), ...(r.froze ? [["The computer froze", "yes"]] : [])].map((row) => {
      const tr = document.createElement("tr");
      tr.append(...row.map((x) => { const c = document.createElement("td"); c.textContent = x; return c; }));
      return tr;
    }));
  }
}
