// How far is care? Page script: loads the data, computes walking times in the browser, and wires every section.

import { makeGraph, travelTimes, improve, Suggester, summarise, cellOf } from "./engine.js";
import {
  loadData, tokens, hexToRgb, bandOf, BAND_LABELS, makeMap, drawRaster, drawOutlines, svgEl, pathFor,
  showTooltip, hideTooltip, fmt, pct, fmtMillions, seededRandom, legendItems,
} from "./mapkit.js";

const D = await loadData();
const { meta, population, districtIds } = D;
const districts = D.districts.districts;
const byId = new Map(districts.map((d) => [d.id, d]));
const graph = makeGraph(meta, D.frictionWalk);
const facilityCells = D.facilities.map((f) => cellOf(meta, f.lon, f.lat));
const osmCells = D.osm.map((f) => cellOf(meta, f.lon, f.lat));
const baseTimes = { official: travelTimes(graph, facilityCells) };
const candidates = [];
for (let i = 0; i < graph.n; i++) if (districtIds[i] >= 0 && population[i] > 0) candidates.push(i);

const renderers = []; // re-run on theme change / resize
const rerender = () => renderers.forEach((fn) => fn());
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender);
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(rerender, 200); });

function districtTooltip(id, event, extra = []) {
  const d = byId.get(id);
  showTooltip(event, `${d.district} · ${d.province}`, [
    { value: pct(d.share60), label: "of residents beyond 1 hour's walk" },
    { value: fmt(d.beyond60), label: "people beyond 1 hour" },
    ...extra,
  ]);
}

// ---------------------------------------------------------------- 1. hero dot-density map
{
  const s = summarise(baseTimes.official, population, 60);
  document.getElementById("hero-number").textContent = fmtMillions(s.beyond);
  document.getElementById("hero-share").textContent = pct(s.beyond / s.total);

  // One dot per ~500 people, jittered inside its 1 km cell; far-from-care dots drawn last so they sit on top.
  const rand = seededRandom(2026);
  const dots = [];
  for (const cell of candidates) {
    const expected = population[cell] / 500;
    let k = Math.floor(expected) + (rand() < expected % 1 ? 1 : 0);
    while (k-- > 0) dots.push({ cell, jx: rand(), jy: rand(), band: bandOf(baseTimes.official[cell]) });
  }
  dots.sort((a, b) => a.band - b.band);

  const render = () => {
    const t = tokens();
    const map = makeMap(document.getElementById("hero-map"), meta, { hiRes: true });
    const dpr = window.devicePixelRatio || 1;
    const cssW = map.container.clientWidth;
    const scale = (cssW * dpr) / map.proj.width; // canvas pixels per grid cell
    map.canvas.width = Math.round(cssW * dpr);
    map.canvas.height = Math.round(map.proj.height * scale);
    const ctx = map.canvas.getContext("2d");
    const r = Math.max(0.9 * dpr, scale * 0.32);
    for (const dot of dots) {
      const [cx, cy] = map.proj.cellXY(dot.cell);
      ctx.fillStyle = t.bands[dot.band];
      ctx.globalAlpha = dot.band < 2 ? 0.6 : 1; // people within an hour recede; people far from care stand out
      ctx.beginPath();
      ctx.arc((cx - 0.5 + dot.jx) * scale, (cy - 0.5 + dot.jy) * scale, r, 0, 2 * Math.PI);
      ctx.fill();
    }
    drawOutlines(map, D.outlines);
    drawOutlines(map, D.outlines, { onHover: (id, e) => districtTooltip(id, e) });
    legendItems(document.getElementById("hero-legend"),
      BAND_LABELS.map((label, i) => ({ color: t.bands[i], label, kind: "dot" })));
  };
  renderers.push(render);
  render();
}

// ---------------------------------------------------------------- 2. same data, different story
{
  const VIEWS = {
    share: {
      title: "Share of residents more than 1 hour's walk away",
      text: "This asks where access is worst for the people who live there. The east stands out: in Nyagatare, about one resident in three is more than an hour from care.",
      value: (d) => d.share60, bins: [0.05, 0.10, 0.20, 0.30],
      labels: ["under 5%", "5-10%", "10-20%", "20-30%", "30% or more"], show: (v) => pct(v),
    },
    number: {
      title: "Number of people more than 1 hour's walk away",
      text: "This asks where most of the affected people live, which is what matters when deciding where to build. Large districts move up. The east still dominates: half of everyone beyond an hour lives in five eastern districts.",
      value: (d) => d.beyond60, bins: [25000, 50000, 75000, 100000],
      labels: ["under 25k", "25-50k", "50-75k", "75-100k", "100k or more"], show: (v) => fmt(v),
    },
    area: {
      title: "Land more than 1 hour's walk from care (km²)",
      text: "This is the misleading one. It counts land, not people. Akagera National Park, Lake Kivu and forests are far from any clinic, but few people live there. Districts on Lake Kivu such as Rutsiro and Nyamasheke climb the ranking, although few of their residents are more than an hour away. A map of land is not a map of need.",
      value: (d) => d.areaBeyond60Km2, bins: [50, 100, 250, 500],
      labels: ["under 50", "50-100", "100-250", "250-500", "500 or more"], show: (v) => `${fmt(v)} km²`,
    },
  };
  let view = "share";
  const binOf = (v, bins) => bins.filter((b) => v >= b).length;

  const render = () => {
    const t = tokens();
    const cfg = VIEWS[view];
    const map = makeMap(document.getElementById("views-map"), meta);
    const g = svgEl("g", { class: "choropleth" }, map.svg);
    for (const f of D.outlines.features) {
      const d = byId.get(f.properties.id);
      const v = cfg.value(d);
      const p = svgEl("path", { d: pathFor(f.geometry, map.proj), fill: t.steps[binOf(v, cfg.bins)], tabindex: "0" }, g);
      const tip = (e) => showTooltip(e, `${d.district} · ${d.province}`, [
        { value: cfg.show(v), label: cfg.title.toLowerCase() },
        { value: pct(d.share60), label: "of residents beyond 1 hour" },
        { value: fmt(d.beyond60), label: "people beyond 1 hour" },
        { value: `${fmt(d.areaBeyond60Km2)} km²`, label: "land beyond 1 hour" },
      ]);
      p.addEventListener("pointermove", tip); p.addEventListener("focus", tip);
      p.addEventListener("pointerleave", hideTooltip); p.addEventListener("blur", hideTooltip);
    }
    legendItems(document.getElementById("views-legend"), cfg.labels.map((label, i) => ({ color: t.steps[i], label })));
    document.getElementById("views-title").textContent = cfg.title;
    document.getElementById("views-text").textContent = cfg.text;
    const top = [...districts].sort((a, b) => cfg.value(b) - cfg.value(a)).slice(0, 5);
    document.getElementById("views-top").textContent =
      "Top 5 on this measure: " + top.map((d) => `${d.district} (${cfg.show(cfg.value(d))})`).join(", ") + ".";

    const table = document.getElementById("views-table");
    table.replaceChildren();
    const head = table.createTHead().insertRow();
    for (const h of ["District", "Province", "Share beyond 1 h", "People beyond 1 h", "Land beyond 1 h (km²)"]) {
      const th = document.createElement("th"); th.textContent = h; head.appendChild(th);
    }
    const body = table.createTBody();
    for (const d of [...districts].sort((a, b) => cfg.value(b) - cfg.value(a))) {
      const row = body.insertRow();
      for (const v of [d.district, d.province, pct(d.share60), fmt(d.beyond60), fmt(d.areaBeyond60Km2)]) row.insertCell().textContent = v;
    }
  };
  document.querySelectorAll("#view-toggle button").forEach((b) => b.addEventListener("click", () => {
    view = b.dataset.view;
    document.querySelectorAll("#view-toggle button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    render();
  }));
  renderers.push(render);
  render();
}

// ---------------------------------------------------------------- 3. ridgeline
{
  const step = D.districts.ridgeStepMin, maxMin = D.districts.ridgeMaxMin;
  const split = Math.round(60 / step); // index of the 1-hour point
  const sorted = [...districts].sort((a, b) => b.share60 - a.share60);
  const render = () => {
    const svg = document.getElementById("ridge-chart");
    svg.replaceChildren();
    const width = svg.parentElement.clientWidth - 32;
    const narrow = width < 600;
    const left = narrow ? 92 : 150, right = narrow ? 12 : 20, top = 44, gap = 21, bottom = 34;
    const height = top + gap * sorted.length + bottom;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", width); svg.setAttribute("height", height);
    const x = (m) => left + (m / maxMin) * (width - left - right);
    const vmax = Math.max(...districts.flatMap((d) => d.ridge));
    const yScale = (gap * 3.2) / vmax;

    for (const m of narrow ? [0, 60, 120, 180] : [0, 30, 60, 90, 120, 150, 180]) {
      svgEl("line", { x1: x(m), x2: x(m), y1: top - 10, y2: height - bottom, class: "gridline" }, svg);
      svgEl("text", { x: x(m), y: height - bottom + 16, "text-anchor": "middle" }, svg).textContent =
        m === 60 ? "1 hour" : m === 120 ? "2 hours" : m === 180 ? "3 hours" : `${m} min`;
    }
    svgEl("text", { x: x(90), y: height - 4, "text-anchor": "middle" }, svg).textContent = "Walking time to the nearest health centre or hospital";

    const area = (vals, from, to, base) => {
      let d = `M${x(from * step)},${base}`;
      for (let k = from; k <= to; k++) d += `L${x(k * step).toFixed(1)},${(base - vals[k] * yScale).toFixed(1)}`;
      return d + `L${x(to * step)},${base}Z`;
    };
    const line = (vals, base) => vals.map((v, k) => `${k ? "L" : "M"}${x(k * step).toFixed(1)},${(base - v * yScale).toFixed(1)}`).join("");
    const last = sorted[0].ridge.length - 1;
    sorted.forEach((d, i) => {
      const base = top + gap * (i + 1);
      const row = svgEl("g", { class: "ridge-row", tabindex: "0" }, svg);
      svgEl("path", { d: area(d.ridge, 0, split, base), class: "ridge-near" }, row);
      svgEl("path", { d: area(d.ridge, split, last, base), class: "ridge-far" }, row);
      svgEl("path", { d: line(d.ridge, base), class: "ridge-line" }, row);
      const label = svgEl("text", { x: left - 8, y: base - 3, "text-anchor": "end" }, row);
      label.textContent = d.district;
      if (i < 5) label.setAttribute("class", "label-strong");
      svgEl("rect", { x: 0, y: base - gap, width, height: gap, fill: "transparent", "aria-hidden": "true" }, row);
      const tip = (e) => showTooltip(e, `${d.district} · ${d.province}`, [
        { value: pct(d.share60), label: "of residents beyond 1 hour" },
        { value: `${Math.round(d.medianWalkMin)} min`, label: "median walk (half of residents walk longer)" },
        { value: fmt(d.beyond60), label: "people beyond 1 hour" },
        ...(d.shareBeyondRidgeMax > 0 ? [{ value: pct(d.shareBeyondRidgeMax), label: "beyond 3 hours (off the chart)" }] : []),
      ]);
      row.addEventListener("pointermove", tip); row.addEventListener("focus", tip);
      row.addEventListener("pointerleave", hideTooltip); row.addEventListener("blur", hideTooltip);
    });
    svgEl("line", { x1: x(60), x2: x(60), y1: top - 14, y2: height - bottom, class: "axis", "stroke-dasharray": "4 3" }, svg);
    const t = tokens();
    const key = svgEl("g", {}, svg);
    svgEl("rect", { x: left, y: 4, width: 12, height: 9, fill: t.bands[0], rx: 2 }, key);
    svgEl("text", { x: left + 17, y: 12 }, key).textContent = "within 1 hour";
    const kx = narrow ? left + 96 : left + 110;
    svgEl("rect", { x: kx, y: 4, width: 12, height: 9, fill: t.bands[2], rx: 2 }, key);
    svgEl("text", { x: kx + 17, y: 12 }, key).textContent = "more than 1 hour";
  };
  renderers.push(render);
  render();
}

// ---------------------------------------------------------------- 4. placement animation
{
  const goals = { coverage: { prefix: "cov" }, time: { prefix: "time" } };
  const baseSummary = summarise(baseTimes.official, population, 60);
  for (const [goal, st] of Object.entries(goals)) {
    st.sites = D.placement[goal].map((s) => cellOf(meta, s.lon, s.lat));
    st.times = Float64Array.from(baseTimes.official);
    st.k = 0;
  }
  const far = D.placement.farthest;
  document.getElementById("placement-note").textContent =
    `For comparison, the "obvious" rule of building where the walk is longest today ("farthest-first") brings only ` +
    `${fmt(far[far.length - 1].people_brought_within_1h_cumulative)} people within an hour with 50 centres: the longest ` +
    `walks are at the edges of forests, parks and lakes, where few people live. Numbers here are recomputed in your browser; ` +
    `they can differ from the analysis notebook in the last digit.`;

  const setN = (n) => {
    for (const st of Object.values(goals)) {
      if (n < st.k) { st.times = Float64Array.from(baseTimes.official); st.k = 0; }
      while (st.k < n) improve(graph, st.times, st.sites[st.k++]);
    }
    draw();
  };
  const maps = {};
  const draw = () => {
    const t = tokens();
    const farRgb = hexToRgb(t.far), landRgb = hexToRgb(t.land);
    for (const [goal, st] of Object.entries(goals)) {
      if (!maps[goal]) {
        maps[goal] = makeMap(document.getElementById(`${st.prefix}-map`), meta);
        drawOutlines(maps[goal], D.outlines);
        const fg = svgEl("g", {}, maps[goal].svg);
        for (const c of facilityCells) {
          const [x, y] = maps[goal].proj.cellXY(c);
          svgEl("circle", { cx: x, cy: y, r: 0.55, fill: "var(--facility)" }, fg);
        }
        maps[goal].sites = svgEl("g", {}, maps[goal].svg);
      }
      const map = maps[goal];
      drawRaster(map, meta, (cell) => (districtIds[cell] < 0 ? null
        : population[cell] > 0 && st.times[cell] > 60 ? farRgb : landRgb));
      map.sites.replaceChildren();
      for (let i = 0; i < st.k; i++) {
        const [x, y] = map.proj.cellXY(st.sites[i]);
        svgEl("circle", { cx: x, cy: y, r: 2.6, fill: t[goal], stroke: t.surface, "stroke-width": 0.8 }, map.sites);
      }
      const s = summarise(st.times, population, 60);
      document.getElementById(`${st.prefix}-people`).textContent = fmt(baseSummary.beyond - s.beyond);
      document.getElementById(`${st.prefix}-avg`).textContent = s.average.toFixed(1);
    }
    document.getElementById("n-label").textContent = String(goals.coverage.k);
    document.getElementById("n-sites").value = String(goals.coverage.k);
  };
  const slider = document.getElementById("n-sites");
  slider.addEventListener("input", () => { stop(); setN(Number(slider.value)); });
  let timer = null;
  const playBtn = document.getElementById("play");
  const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = "Play"; };
  playBtn.addEventListener("click", () => {
    if (timer) return stop();
    if (goals.coverage.k >= 50) setN(0);
    playBtn.textContent = "Pause";
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    timer = setInterval(() => {
      const next = reduced ? 50 : goals.coverage.k + 1;
      setN(next);
      if (next >= 50) stop();
    }, 220);
  });
  renderers.push(() => { for (const k of Object.keys(maps)) delete maps[k]; draw(); });
  draw();
}

// ---------------------------------------------------------------- 5. explorer
{
  const state = { baseline: "official", threshold: 60, goal: "coverage", clinics: [], times: null, start: null };
  const suggesters = new Map();
  const el = (id) => document.getElementById(id);
  const progress = el("ex-progress");
  let map = null;

  const baseFor = (name) => {
    if (!baseTimes[name]) baseTimes[name] = travelTimes(graph, [...facilityCells, ...osmCells]);
    return baseTimes[name];
  };
  const recompute = () => {
    state.times = Float64Array.from(baseFor(state.baseline));
    for (const c of state.clinics) improve(graph, state.times, c.cell);
    state.start = summarise(baseFor(state.baseline), population, state.threshold);
  };
  const invalidate = () => suggesters.clear(); // stored gains are only valid while centres are being added

  const addClinic = (cell, source) => {
    const before = summarise(state.times, population, state.threshold).beyond;
    improve(graph, state.times, cell);
    const after = summarise(state.times, population, state.threshold).beyond;
    state.clinics.push({ cell, source, gain: before - after, district: byId.get(districtIds[cell])?.district ?? "" });
    draw();
  };
  const removeClinic = (index) => {
    state.clinics.splice(index, 1);
    invalidate(); recompute(); draw();
  };

  const draw = () => {
    const t = tokens();
    const bandRgb = t.bands.map(hexToRgb), landRgb = hexToRgb(t.land);
    if (!map) {
      map = makeMap(el("ex-map"), meta);
      drawOutlines(map, D.outlines);
      map.facilities = svgEl("g", {}, map.svg);
      map.clinics = svgEl("g", {}, map.svg);
      map.svg.addEventListener("click", onClick);
      map.svg.addEventListener("pointermove", onHover);
      map.svg.addEventListener("pointerleave", hideTooltip);
    }
    drawRaster(map, meta, (cell) => (districtIds[cell] < 0 ? null
      : population[cell] > 0 ? bandRgb[Math.min(3, bandFor(state.times[cell]))] : landRgb));
    map.facilities.replaceChildren();
    for (const c of facilityCells) {
      const [x, y] = map.proj.cellXY(c);
      svgEl("circle", { cx: x, cy: y, r: 0.6, fill: t.facility }, map.facilities);
    }
    if (state.baseline === "osm") for (const c of osmCells) {
      const [x, y] = map.proj.cellXY(c);
      svgEl("circle", { cx: x, cy: y, r: 1.2, fill: "none", stroke: t.facility, "stroke-width": 0.5 }, map.facilities);
    }
    map.clinics.replaceChildren();
    state.clinics.forEach((c, i) => {
      const [x, y] = map.proj.cellXY(c.cell);
      svgEl("circle", { cx: x, cy: y, r: 3, fill: t.clinic, stroke: t.surface, "stroke-width": 1 }, map.clinics);
      // Number inside a categorical fill: white, per the palette's label-in-fill rule.
      const label = svgEl("text", { x, y: y + 1.3, "text-anchor": "middle", "font-size": 3.4, "pointer-events": "none" }, map.clinics);
      label.textContent = String(i + 1);
      label.style.fill = "#ffffff";
    });

    const s = summarise(state.times, population, state.threshold);
    const thLabel = state.threshold === 60 ? "1 hour" : state.threshold === 120 ? "2 hours" : "30 minutes";
    el("ex-beyond").textContent = fmt(s.beyond);
    el("ex-beyond-label").textContent = `people beyond ${thLabel}`;
    el("ex-beyond-delta").textContent = state.clinics.length
      ? `${fmt(state.start.beyond - s.beyond)} fewer than with today's facilities` : "with today's facilities";
    el("ex-avg").textContent = s.average.toFixed(1);
    el("ex-avg-delta").textContent = state.clinics.length ? `down from ${state.start.average.toFixed(1)}` : "";
    const list = el("ex-list");
    list.replaceChildren();
    if (!state.clinics.length) {
      const li = document.createElement("li"); li.className = "muted"; li.textContent = "None yet. Click the map to add one."; list.appendChild(li);
    }
    state.clinics.forEach((c, i) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = `${i + 1}. ${c.district}${c.source === "suggested" ? " (suggested)" : ""}`;
      const val = document.createElement("span");
      val.textContent = `+${fmt(c.gain)} within ${thLabel}`;
      li.append(name, val);
      list.appendChild(li);
    });
    el("ex-undo").disabled = !state.clinics.length;
    legendItems(el("ex-legend"), [
      ...BAND_LABELS.map((label, i) => ({ color: t.bands[i], label })),
      { color: t.land, label: "no residents" },
      { color: t.facility, label: "existing facility", kind: "dot" },
      { color: t.clinic, label: "new health centre", kind: "dot" },
    ]);
  };
  const bandFor = (minutes) => bandOf(minutes);

  const nearestClinic = (cell) => {
    const [cx, cy] = map.proj.cellXY(cell);
    let best = -1, bestD = 2.5;
    state.clinics.forEach((c, i) => {
      const [x, y] = map.proj.cellXY(c.cell);
      const d = Math.hypot(x - cx, y - cy);
      if (d < bestD) { best = i; bestD = d; }
    });
    return best;
  };
  function onClick(e) {
    const cell = map.proj.cellAt(...map.toMapUnits(e));
    if (cell < 0 || districtIds[cell] < 0) { progress.textContent = "Pick a point inside Rwanda."; return; }
    const near = nearestClinic(cell);
    if (near >= 0) { removeClinic(near); progress.textContent = "Removed."; return; }
    progress.textContent = "";
    addClinic(cell, "you");
  }
  function onHover(e) {
    const cell = map.proj.cellAt(...map.toMapUnits(e));
    if (cell < 0 || districtIds[cell] < 0) return hideTooltip();
    const d = byId.get(districtIds[cell]);
    showTooltip(e, d.district, [
      { value: `${Math.round(state.times[cell])} min`, label: "walk to the nearest health centre or hospital" },
      { value: fmt(population[cell]), label: "people in this 1 km cell" },
    ]);
  }

  const suggest = async (count) => {
    const key = `${state.baseline}|${state.goal}|${state.threshold}`;
    let s = suggesters.get(key);
    const buttons = ["ex-suggest", "ex-suggest5", "ex-undo", "ex-reset"].map(el);
    buttons.forEach((b) => (b.disabled = true));
    try {
      if (!s) {
        s = new Suggester(graph, population, candidates, state.goal, state.threshold);
        await s.init(state.times, (f) => (progress.textContent = `Checking every possible site… ${Math.round(f * 100)}%`));
        suggesters.set(key, s);
      }
      for (let i = 0; i < count; i++) {
        const { cell, gain } = s.next(state.times);
        if (gain <= 0) { progress.textContent = "No site would bring anyone else within reach."; break; }
        addClinic(cell, "suggested");
        await new Promise((r) => setTimeout(r, 0));
      }
      if (!progress.textContent.startsWith("No site")) progress.textContent = "";
    } finally {
      buttons.forEach((b) => (b.disabled = false));
      el("ex-undo").disabled = !state.clinics.length;
    }
  };

  el("ex-suggest").addEventListener("click", () => suggest(1));
  el("ex-suggest5").addEventListener("click", () => suggest(5));
  el("ex-undo").addEventListener("click", () => state.clinics.length && removeClinic(state.clinics.length - 1));
  el("ex-reset").addEventListener("click", () => { state.clinics = []; invalidate(); recompute(); draw(); progress.textContent = ""; });
  el("ex-threshold").addEventListener("change", (e) => {
    state.threshold = Number(e.target.value);
    recompute(); // clinic gains were measured at the old threshold; recount them at the new one
    const times = Float64Array.from(baseFor(state.baseline));
    for (const c of state.clinics) {
      const before = summarise(times, population, state.threshold).beyond;
      improve(graph, times, c.cell);
      c.gain = before - summarise(times, population, state.threshold).beyond;
    }
    draw();
  });
  el("ex-baseline").addEventListener("change", (e) => {
    state.baseline = e.target.value; state.clinics = []; invalidate(); recompute(); draw();
    progress.textContent = state.baseline === "osm" ? "Added 56 health centres found only in OpenStreetMap (hollow circles)." : "";
  });
  el("ex-goal").addEventListener("change", (e) => { state.goal = e.target.value; });
  renderers.push(() => { map = null; draw(); });
  recompute();
  draw();
}

// ---------------------------------------------------------------- 6. hospitals: transport what-if
{
  const slider = document.getElementById("vehicle-share");
  const order = new Map(); // district -> row group (kept so rows can slide to new positions)
  const valueOf = (d, p) => ((1 - p) * d.hospWalkBeyond120 + p * d.hospMotorBeyond120) / d.population;
  let svgWidth = 0;
  let xScale = (v) => v;
  const render = () => {
    const svg = document.getElementById("hosp-chart");
    const p = Number(slider.value) / 100;
    document.getElementById("vehicle-label").textContent = `${slider.value}%`;
    const width = svg.parentElement.clientWidth - 32;
    const left = 110, right = 56, top = 22, rowH = 17;
    const height = top + rowH * districts.length + 8;
    if (width !== svgWidth) { // (re)build the chart frame
      svgWidth = width;
      svg.replaceChildren(); order.clear();
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute("width", width); svg.setAttribute("height", height);
      const x = (v) => left + v * (width - left - right);
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        svgEl("line", { x1: x(v), x2: x(v), y1: top - 4, y2: height - 4, class: "gridline" }, svg);
        svgEl("text", { x: x(v), y: top - 8, "text-anchor": "middle" }, svg).textContent = `${v * 100}%`;
      }
      for (const d of districts) {
        const row = svgEl("g", { class: "bar-row", tabindex: "0" }, svg);
        row.bar = svgEl("rect", { x: left, y: 2, height: rowH - 5, rx: 2, class: "bar" }, row);
        row.name = svgEl("text", { x: left - 8, y: rowH - 6, "text-anchor": "end" }, row);
        row.name.textContent = d.district;
        row.val = svgEl("text", { y: rowH - 6 }, row);
        svgEl("rect", { x: 0, y: 0, width, height: rowH, fill: "transparent" }, row);
        const tip = (e) => {
          const q = Number(slider.value) / 100;
          showTooltip(e, `${d.district} · ${d.province}`, [
            { value: pct(valueOf(d, q)), label: `of residents more than 2 hours from a hospital (${slider.value}% with a vehicle)` },
            { value: pct(d.hospWalkBeyond120 / d.population), label: "if everyone walks" },
            { value: pct(d.hospMotorBeyond120 / d.population), label: "if everyone has a vehicle" },
          ]);
        };
        row.addEventListener("pointermove", tip); row.addEventListener("focus", tip);
        row.addEventListener("pointerleave", hideTooltip); row.addEventListener("blur", hideTooltip);
        order.set(d.district, row);
      }
      xScale = x;
    }
    const sorted = [...districts].sort((a, b) => valueOf(b, p) - valueOf(a, p));
    sorted.forEach((d, i) => {
      const row = order.get(d.district);
      const v = valueOf(d, p);
      row.style.transform = `translate(0px, ${top + i * rowH}px)`;
      row.bar.setAttribute("width", Math.max(0, xScale(v) - left));
      row.val.setAttribute("x", xScale(v) + 5);
      row.val.textContent = i < 5 ? pct(v, 0) : "";
      row.name.setAttribute("class", i < 5 ? "label-strong" : "");
    });
    const people = districts.reduce((sum, d) => sum + (1 - p) * d.hospWalkBeyond120 + p * d.hospMotorBeyond120, 0);
    const total = districts.reduce((sum, d) => sum + d.population, 0);
    document.getElementById("hosp-number").textContent = fmtMillions(people);
    document.getElementById("hosp-text").textContent =
      `${pct(people / total)} of residents. Most affected: ${sorted.slice(0, 3).map((d) => d.district).join(", ")}. ` +
      (p === 0 ? "With everyone walking, hospitals are far for much of the country."
        : p === 1 ? "With a vehicle for everyone, almost no one is more than 2 hours from a hospital."
        : "In this what-if, each extra 10% of residents with transport closes a tenth of the gap between the two extremes.");
  };
  slider.addEventListener("input", render);
  renderers.push(() => { svgWidth = 0; render(); });
  render();
}
