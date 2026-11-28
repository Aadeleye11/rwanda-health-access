// Runs the browser engine (docs/js/engine.js) under Node so tests/test_web_engine.py can compare it with Python.
//
//   node tests/js/check_engine.mjs times <spec.json> <out.bin>
//       spec: {meta, frictionFile (float32 .bin) or friction (array), sources: [cell, ...]}; writes float64 times.
//   node tests/js/check_engine.mjs greedy <goal> <n> <out.json>
//       greedy suggestions on the real exported data (docs/data), official facility list, 60-minute threshold.

import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { makeGraph, travelTimes, improve, Suggester, summarise, cellOf } from "../../docs/js/engine.js";

const DATA = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "docs", "data");
const f32 = (path) => { const b = readFileSync(path); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const i8 = (path) => { const b = readFileSync(path); return new Int8Array(b.buffer, b.byteOffset, b.byteLength); };

const [mode, ...args] = process.argv.slice(2);

if (mode === "times") {
  const [specPath, outPath] = args;
  const spec = JSON.parse(readFileSync(specPath, "utf8"));
  const friction = spec.frictionFile ? f32(spec.frictionFile) : Float64Array.from(spec.friction, (v) => (v === null ? NaN : v));
  const g = makeGraph(spec.meta, friction);
  const times = travelTimes(g, spec.sources);
  writeFileSync(outPath, Buffer.from(times.buffer));
} else if (mode === "greedy") {
  const [goal, nStr, outPath] = args;
  const meta = JSON.parse(readFileSync(join(DATA, "grid.json"), "utf8"));
  const g = makeGraph(meta, f32(join(DATA, "friction_walking.bin")));
  const population = f32(join(DATA, "population.bin"));
  const ids = i8(join(DATA, "district_ids.bin"));
  const facilities = JSON.parse(readFileSync(join(DATA, "facilities.json"), "utf8"));
  const times = travelTimes(g, facilities.map((f) => cellOf(meta, f.lon, f.lat)));
  const candidates = [];
  for (let i = 0; i < g.n; i++) if (ids[i] >= 0 && population[i] > 0) candidates.push(i);
  const start = Date.now();
  const s = new Suggester(g, population, candidates, goal, 60);
  await s.init(times);
  const initMs = Date.now() - start;
  const steps = [];
  for (let k = 0; k < Number(nStr); k++) {
    const { cell, gain } = s.next(times);
    improve(g, times, cell);
    const sum = summarise(times, population, 60);
    steps.push({ cell, gain, beyond: sum.beyond, average: sum.average });
  }
  writeFileSync(outPath, JSON.stringify({ initMs, totalMs: Date.now() - start, steps }));
} else {
  console.error("usage: check_engine.mjs times|greedy ...");
  process.exit(2);
}
