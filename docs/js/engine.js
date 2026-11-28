// Travel-time engine for the browser: the same cost-distance method as src/traveltime.py.
//
// Every 1 km cell is a node joined to its 8 neighbours. Moving between two neighbouring cells costs
//   minutes = (friction_a + friction_b) / 2 x distance between the cell centres (metres)
// East-west distances shrink with latitude (one width per row); diagonals use Pythagoras with the mean width of the
// two rows. Cells with no friction data have no edges. tests/test_web_engine.py checks that this file gives the same
// answers as the Python engine.

const DIRS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

/** Precompute the 8 edge costs of every cell. friction: Float32Array (rows*cols), NaN = no data. */
export function makeGraph(meta, friction) {
  const { rows, cols } = meta;
  const w = meta.cellWidthM;
  const h = meta.cellHeightM;
  const cost = new Float64Array(rows * cols * 8).fill(Infinity);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      const fa = friction[i];
      if (!Number.isFinite(fa)) continue;
      for (let k = 0; k < 8; k++) {
        const [dr, dc] = DIRS[k];
        const r2 = r + dr, c2 = c + dc;
        if (r2 < 0 || r2 >= rows || c2 < 0 || c2 >= cols) continue;
        const fb = friction[r2 * cols + c2];
        if (!Number.isFinite(fb)) continue;
        let dist;
        if (dr === 0) dist = w[r];
        else if (dc === 0) dist = h;
        else { const mw = (w[r] + w[r2]) / 2; dist = Math.sqrt(mw * mw + h * h); }
        cost[i * 8 + k] = ((fa + fb) / 2) * dist;
      }
    }
  }
  const offsets = DIRS.map(([dr, dc]) => dr * cols + dc);
  return { rows, cols, n: rows * cols, cost, offsets };
}

/** Minimal binary min-heap of (priority, node). Duplicates allowed; stale entries are skipped by the caller. */
class Heap {
  constructor(capacity = 1024) { this.p = new Float64Array(capacity); this.v = new Int32Array(capacity); this.size = 0; this.lastPriority = 0; }
  push(priority, node) {
    if (this.size === this.p.length) {
      const p = new Float64Array(this.size * 2); p.set(this.p); this.p = p;
      const v = new Int32Array(this.size * 2); v.set(this.v); this.v = v;
    }
    let i = this.size++;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.p[parent] <= priority) break;
      this.p[i] = this.p[parent]; this.v[i] = this.v[parent]; i = parent;
    }
    this.p[i] = priority; this.v[i] = node;
  }
  pop() { // returns node; priority is left in this.lastPriority
    const top = this.v[0]; this.lastPriority = this.p[0];
    const lastP = this.p[--this.size], lastV = this.v[this.size];
    let i = 0;
    for (;;) {
      let child = 2 * i + 1;
      if (child >= this.size) break;
      if (child + 1 < this.size && this.p[child + 1] < this.p[child]) child++;
      if (this.p[child] >= lastP) break;
      this.p[i] = this.p[child]; this.v[i] = this.v[child]; i = child;
    }
    this.p[i] = lastP; this.v[i] = lastV;
    return top;
  }
}

/** Settle every cell reachable from the cells already in `heap` (Dijkstra), lowering `times` in place. */
function settle(g, times, heap, limit) {
  const { cost, offsets } = g;
  while (heap.size) {
    const u = heap.pop();
    const du = heap.lastPriority;
    if (du > times[u]) continue; // stale heap entry
    const base = u * 8;
    for (let k = 0; k < 8; k++) {
      const c = cost[base + k];
      if (c === Infinity) continue; // no edge (no data, or the grid edge)
      const v = u + offsets[k];
      const dv = du + c;
      if (dv < times[v] && dv <= limit) { times[v] = dv; heap.push(dv, v); }
    }
  }
}

/** Minutes from every cell to the nearest source cell (Infinity if unreachable). All sources start together. */
export function travelTimes(g, sources) {
  const times = new Float64Array(g.n).fill(Infinity);
  const heap = new Heap(4096);
  for (const s of sources) if (s >= 0 && times[s] !== 0) { times[s] = 0; heap.push(0, s); }
  settle(g, times, heap, Infinity);
  return times;
}

/**
 * Add one source at `cell`: lower `times` (in place) wherever the new source is nearer.
 * Only cells that actually get nearer are explored, so adding a clinic is fast.
 * Correct because the old times are themselves shortest-path times on the same graph: if a cell gets nearer,
 * every cell on its new shortest path does too.
 */
const sharedHeap = new Heap(4096);
export function improve(g, times, cell, limit = Infinity) {
  if (!(0 < times[cell])) return; // already a source (time 0)
  sharedHeap.size = 0;
  times[cell] = 0; sharedHeap.push(0, cell);
  settle(g, times, sharedHeap, limit);
}

/**
 * Gain calculator for single candidate sites. Runs a Dijkstra from the site out to `limit` minutes, only through
 * cells where the site would be nearer than existing care, and adds up either the people newly brought within
 * `threshold` (coverage) or the person-minutes saved (time). Same answer as checking every cell within `limit`.
 * Scratch arrays are reused across calls: a "stamp" marks which entries belong to the current call.
 */
export function makeGainer(g) {
  const dist = new Float64Array(g.n);
  const stamp = new Int32Array(g.n);
  const heap = new Heap(1024);
  const { cost, offsets } = g;
  let current = 0;
  return function gain(cell, limit, times, population, coverage, threshold) {
    current++;
    heap.size = 0;
    dist[cell] = 0; stamp[cell] = current; heap.push(0, cell);
    let total = 0;
    while (heap.size) {
      const u = heap.pop();
      const du = heap.lastPriority;
      if (du > dist[u]) continue;
      const tu = times[u];
      // Prune: if the site isn't nearer than existing care here, it isn't nearer anywhere beyond this cell either
      // (today's times are shortest paths, so the triangle inequality holds). Such cells add nothing to either goal.
      if (du >= tu) continue;
      const p = population[u];
      if (p > 0) {
        if (coverage) { if (tu > threshold && du <= threshold) total += p; }
        else total += p * (tu - du);
      }
      const base = u * 8;
      for (let k = 0; k < 8; k++) {
        const c = cost[base + k];
        if (c === Infinity) continue;
        const v = u + offsets[k];
        const dv = du + c;
        if (dv <= limit && (stamp[v] !== current || dv < dist[v])) { dist[v] = dv; stamp[v] = current; heap.push(dv, v); }
      }
    }
    return total;
  };
}

/** Let the page repaint between chunks of work (MessageChannel isn't throttled like setTimeout in hidden tabs). */
function yieldToPage() {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => { channel.port1.close(); resolve(); };
    channel.port2.postMessage(0);
  });
}

/**
 * Lazy greedy suggestions (same answers as plain greedy, much faster).
 * Adding a site can only lower other sites' gains, so stored gains stay valid upper bounds while sites are added.
 * After a site is removed or the baseline changes, create a new Suggester.
 */
export class Suggester {
  constructor(g, population, candidates, goal, threshold, timeLimit = 120) {
    // Coverage only needs to look `threshold` minutes out; the walking-time goal looks 2 hours out, as in notebook 04.
    const limit = goal === "coverage" ? threshold : timeLimit;
    Object.assign(this, { g, population, candidates, goal, threshold, limit });
    this.gain = makeGainer(g);
    this.coverage = goal === "coverage";
    this.ready = false;
  }

  /** Compute every candidate's gain once. Yields to the page every `chunk` candidates (progress callback 0..1). */
  async init(times, onProgress = () => {}, chunk = 1500) {
    const m = this.candidates.length;
    this.bound = new Float64Array(m);
    // Coverage shortcut: a site can only help if someone beyond the threshold lives within the threshold of it.
    // One pass from all such people marks the sites worth checking; every other site's gain is exactly 0.
    let useful = null;
    if (this.goal === "coverage") {
      useful = new Float64Array(this.g.n).fill(Infinity);
      for (let i = 0; i < this.g.n; i++) {
        if (this.population[i] > 0 && times[i] > this.threshold) improve(this.g, useful, i, this.threshold);
      }
    }
    for (let j = 0; j < m; j++) {
      const cell = this.candidates[j];
      this.bound[j] = useful && !(useful[cell] <= this.threshold) ? 0
        : this.gain(cell, this.limit, times, this.population, this.coverage, this.threshold);
      if (j % chunk === chunk - 1) { onProgress(j / m); await yieldToPage(); }
    }
    // Order candidates by (gain desc, index asc), matching Python's argmax tie-break.
    this.order = Array.from({ length: m }, (_, j) => j).sort((a, b) => this.bound[b] - this.bound[a] || a - b);
    this.ready = true;
    onProgress(1);
  }

  /** Best next site given current times. Returns {cell, gain} (does not modify times). */
  next(times) {
    for (;;) {
      const j = this.order[0];
      const fresh = this.gain(this.candidates[j], this.limit, times, this.population, this.coverage, this.threshold);
      this.bound[j] = fresh;
      // Re-insert j at its new position (the array is short enough to keep sorted by insertion).
      this.order.shift();
      let lo = 0, hi = this.order.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1, o = this.order[mid];
        if (this.bound[o] > fresh || (this.bound[o] === fresh && o < j)) lo = mid + 1; else hi = mid;
      }
      this.order.splice(lo, 0, j);
      if (this.order[0] === j) return { cell: this.candidates[j], gain: fresh };
    }
  }
}

/** People beyond `threshold` minutes, and the population-weighted average time (cells with people only). */
export function summarise(times, population, threshold) {
  let beyond = 0, total = 0, weighted = 0;
  for (let i = 0; i < times.length; i++) {
    const p = population[i];
    if (p <= 0) continue;
    total += p;
    weighted += p * times[i];
    if (!(times[i] <= threshold)) beyond += p;
  }
  return { beyond, total, average: weighted / total };
}

/** Grid cell index of a (lon, lat) point, or -1 if outside the grid. */
export function cellOf(meta, lon, lat) {
  const t = meta.transform;
  const c = Math.floor((lon - t.c) / t.a);
  const r = Math.floor((lat - t.f) / t.e);
  if (r < 0 || r >= meta.rows || c < 0 || c >= meta.cols) return -1;
  return r * meta.cols + c;
}
