// Shared helpers: data loading, colours from CSS tokens, map projection, raster + SVG maps, tooltip, formatting.

const SVG_NS = "http://www.w3.org/2000/svg";

export async function loadData(base = "data/") {
  const bin = async (name, Type) => new Type(await (await fetch(base + name)).arrayBuffer());
  const json = async (name) => (await fetch(base + name)).json();
  const [meta, frictionWalk, population, districtIds, facilities, osm, placement, districts, outlines] = await Promise.all([
    json("grid.json"), bin("friction_walking.bin", Float32Array), bin("population.bin", Float32Array),
    bin("district_ids.bin", Int8Array), json("facilities.json"), json("osm_health_centres.json"),
    json("placement.json"), json("districts.json"), json("districts.geojson"),
  ]);
  return { meta, frictionWalk, population, districtIds, facilities, osm, placement, districts, outlines };
}

/** Current colour tokens (they change with light/dark mode). */
export function tokens() {
  const css = getComputedStyle(document.documentElement);
  const get = (name) => css.getPropertyValue(name).trim();
  return {
    ink: get("--ink"), ink2: get("--ink-2"), surface: get("--surface"), land: get("--land"), far: get("--far"),
    facility: get("--facility"), grid: get("--grid"), baseline: get("--baseline"),
    bands: ["--t1", "--t2", "--t3", "--t4"].map(get), steps: ["--s1", "--s2", "--s3", "--s4", "--s5"].map(get),
    coverage: get("--coverage"), time: get("--time"), farthest: get("--farthest"), clinic: get("--clinic"),
  };
}

export function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** Walking-time band (0-3) used everywhere: under 30 min, 30-60, 1-2 hours, over 2 hours. */
export const BAND_LIMITS = [30, 60, 120];
export const BAND_LABELS = ["under 30 min", "30-60 min", "1-2 hours", "over 2 hours"];
export function bandOf(minutes) {
  if (minutes < 30) return 0;
  if (minutes < 60) return 1;
  if (minutes < 120) return 2;
  return 3;
}

/** Projection from lon/lat to map units (1 unit = 1 grid cell), cropped to the window that contains Rwanda. */
export function projection(meta) {
  const t = meta.transform, w = meta.window;
  return {
    width: w.col1 - w.col0, height: w.row1 - w.row0,
    x: (lon) => (lon - t.c) / t.a - w.col0,
    y: (lat) => (lat - t.f) / t.e - w.row0,
    cellXY: (cell) => [(cell % meta.cols) - w.col0 + 0.5, Math.floor(cell / meta.cols) - w.row0 + 0.5],
    cellAt: (x, y) => { // map units -> grid cell (or -1)
      const c = Math.floor(x) + w.col0, r = Math.floor(y) + w.row0;
      return r < 0 || r >= meta.rows || c < 0 || c >= meta.cols ? -1 : r * meta.cols + c;
    },
  };
}

export function svgEl(tag, attrs = {}, parent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

/** SVG path data for a GeoJSON (Multi)Polygon in map units. */
export function pathFor(geometry, proj) {
  const polys = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
  let d = "";
  for (const poly of polys) for (const ring of poly) {
    d += ring.map(([lon, lat], i) => `${i ? "L" : "M"}${proj.x(lon).toFixed(2)},${proj.y(lat).toFixed(2)}`).join("") + "Z";
  }
  return d;
}

/**
 * A map: a canvas (pixel per grid cell, or high resolution) under an SVG overlay, both in map units.
 * Returns {container, canvas, svg, proj, toMapUnits(event)}.
 */
export function makeMap(container, meta, { hiRes = false } = {}) {
  const proj = projection(meta);
  container.replaceChildren();
  container.style.aspectRatio = `${proj.width} / ${proj.height}`;
  const canvas = document.createElement("canvas");
  if (!hiRes) { canvas.className = "raster"; canvas.width = proj.width; canvas.height = proj.height; }
  container.appendChild(canvas);
  const svg = svgEl("svg", { viewBox: `0 0 ${proj.width} ${proj.height}`, preserveAspectRatio: "none" });
  container.appendChild(svg);
  const toMapUnits = (event) => {
    const r = svg.getBoundingClientRect();
    return [((event.clientX - r.left) / r.width) * proj.width, ((event.clientY - r.top) / r.height) * proj.height];
  };
  return { container, canvas, svg, proj, toMapUnits };
}

/** Paint one colour per grid cell. colorOf(cell) returns [r, g, b] or null (transparent). */
export function drawRaster(map, meta, colorOf) {
  const { proj, canvas } = map;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(proj.width, proj.height);
  const w = meta.window;
  for (let y = 0; y < proj.height; y++) {
    for (let x = 0; x < proj.width; x++) {
      const rgb = colorOf((y + w.row0) * meta.cols + (x + w.col0));
      if (!rgb) continue;
      const o = (y * proj.width + x) * 4;
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** District outlines (and optional hover targets) on a map's SVG. */
export function drawOutlines(map, outlines, { onHover = null, className = "outline" } = {}) {
  const g = svgEl("g", {}, map.svg);
  for (const f of outlines.features) {
    const p = svgEl("path", { d: pathFor(f.geometry, map.proj), class: onHover ? "district-hit" : className }, g);
    if (onHover) {
      p.setAttribute("tabindex", "0");
      p.addEventListener("pointermove", (e) => onHover(f.properties.id, e));
      p.addEventListener("focus", (e) => onHover(f.properties.id, e));
      p.addEventListener("pointerleave", hideTooltip);
      p.addEventListener("blur", hideTooltip);
    }
  }
  return g;
}

// ---------- tooltip (built with textContent only: labels are data) ----------
const tip = () => document.getElementById("tooltip");

/** rows: [{value, label, color?}] ; title: string. */
export function showTooltip(event, title, rows) {
  const el = tip();
  el.replaceChildren();
  const head = document.createElement("div");
  head.className = "tt-label";
  head.textContent = title;
  el.appendChild(head);
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "tt-row";
    if (row.color) {
      const key = document.createElement("span");
      key.className = "line-key";
      key.style.borderColor = row.color;
      line.appendChild(key);
    }
    const v = document.createElement("span");
    v.className = "tt-value";
    v.textContent = row.value;
    const l = document.createElement("span");
    l.className = "tt-label";
    l.textContent = row.label;
    line.append(v, l);
    el.appendChild(line);
  }
  let x = event.clientX, y = event.clientY;
  if (x === undefined) { // keyboard focus: place near the element
    const r = event.target.getBoundingClientRect();
    x = r.left + r.width / 2; y = r.top + r.height / 2;
  }
  el.style.opacity = "1";
  const w = el.offsetWidth, h = el.offsetHeight;
  el.style.left = `${Math.min(x + 14, window.innerWidth - w - 8)}px`;
  el.style.top = `${Math.max(8, Math.min(y + 14, window.innerHeight - h - 8))}px`;
}
export function hideTooltip() { tip().style.opacity = "0"; }

// ---------- formatting ----------
const nf = new Intl.NumberFormat("en-GB");
export const fmt = (v) => nf.format(Math.round(v));
export const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const fmtMillions = (v) => `${(v / 1e6).toFixed(2)} million`;

/** Small seeded random generator (so the dot map looks the same on every visit). */
export function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function legendItems(ul, items) {
  ul.replaceChildren();
  for (const { color, label, kind = "swatch" } of items) {
    const li = document.createElement("li");
    const key = document.createElement("span");
    key.className = kind;
    key.style.background = color;
    li.appendChild(key);
    li.appendChild(document.createTextNode(label));
    ul.appendChild(li);
  }
}
