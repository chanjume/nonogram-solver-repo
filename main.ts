// Nonogram solver: line DP + probing + DFS. Deterministic, work-budgeted (no clock, no random).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const CAP = 1000000;

// Reusable scratch. Max line 70, max blocks ~36.
const MAXN = 70, MAXK = 40;
const pref = new Uint8Array((MAXN + 1) * (MAXK + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXK + 1));
const prefc = new Float64Array((MAXN + 1) * (MAXK + 1));
const suffc = new Float64Array((MAXN + 1) * (MAXK + 1));
const lineBuf = new Int8Array(MAXN);
const pz = new Int32Array(MAXN + 1); // prefix count of known-empty cells
const diff = new Int16Array(MAXN + 1);

// Fill pref/suff (+counts) for line[0..n) with clue[0..k). Stride is k+1. False if infeasible.
function lineTables(line: Int8Array, n: number, clue: number[], count: boolean): boolean {
  const k = clue.length, S = k + 1;
  pref.fill(0, 0, (n + 1) * S); suff.fill(0, 0, (n + 1) * S);
  if (count) { prefc.fill(0, 0, (n + 1) * S); suffc.fill(0, 0, (n + 1) * S); }
  for (let i = 0; i < n; i++) pz[i + 1] = pz[i] + (line[i] === 0 ? 1 : 0);
  const okB = (s: number, e: number): boolean => pz[e] - pz[s] === 0;
  pref[0] = 1; if (count) prefc[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ok = line[i - 1] !== 1 && pref[(i - 1) * S] === 1;
    pref[i * S] = ok ? 1 : 0;
    if (count) prefc[i * S] = ok ? prefc[(i - 1) * S] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0, c = 0;
      if (i > 0 && line[i - 1] !== 1 && pref[(i - 1) * S + j] === 1) { v = 1; if (count) c += prefc[(i - 1) * S + j]; }
      if (i >= L) {
        const s = i - L;
        if (okB(s, i)) {
          if (s === 0) { if (j === 1) { v = 1; if (count) c += 1; } }
          else if (line[s - 1] !== 1 && pref[(s - 1) * S + j - 1] === 1) { v = 1; if (count) c += prefc[(s - 1) * S + j - 1]; }
        }
      }
      pref[i * S + j] = v;
      if (count) prefc[i * S + j] = c > CAP ? CAP : c;
    }
  }
  suff[n * S] = 1; if (count) suffc[n * S] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const ok = line[i] !== 1 && suff[(i + 1) * S] === 1;
    suff[i * S] = ok ? 1 : 0;
    if (count) suffc[i * S] = ok ? suffc[(i + 1) * S] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const L = clue[k - j];
    for (let i = n; i >= 0; i--) {
      let v = 0, c = 0;
      if (i < n && line[i] !== 1 && suff[(i + 1) * S + j] === 1) { v = 1; if (count) c += suffc[(i + 1) * S + j]; }
      if (i + L <= n) {
        const e = i + L;
        if (okB(i, e)) {
          if (e === n) { if (j === 1) { v = 1; if (count) c += 1; } }
          else if (line[e] !== 1 && suff[(e + 1) * S + j - 1] === 1) { v = 1; if (count) c += suffc[(e + 1) * S + j - 1]; }
        }
      }
      suff[i * S + j] = v;
      if (count) suffc[i * S + j] = c > CAP ? CAP : c;
    }
  }
  return pref[n * S + k] === 1;
}

// canF/canE per cell, using tables just built (count=false).
function linePoss(line: Int8Array, n: number, clue: number[], canF: Uint8Array, canE: Uint8Array): boolean {
  if (!lineTables(line, n, clue, false)) return false;
  const k = clue.length, S = k + 1;
  for (let p = 0; p < n; p++) canE[p] = 0;
  for (let p = 0; p < n; p++) {
    if (line[p] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (pref[p * S + j] && suff[(p + 1) * S + (k - j)]) { canE[p] = 1; break; }
    }
  }
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (pz[e] - pz[s] !== 0) continue;
      const pre = s === 0 ? j === 0 : (line[s - 1] !== 1 && pref[(s - 1) * S + j] === 1);
      if (!pre) continue;
      const suf = e === n ? (k - j - 1) === 0 : (line[e] !== 1 && suff[(e + 1) * S + (k - j - 1)] === 1);
      if (suf) { diff[s]++; diff[e]--; }
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) { acc += diff[p]; canF[p] = acc > 0 ? 1 : 0; }
  return true;
}

// Placement count + per-cell fill counts (fallback guessing). Returns total (0 if infeasible).
const fillCnt = new Float64Array(MAXN);
function lineCounts(line: Int8Array, n: number, clue: number[]): number {
  if (!lineTables(line, n, clue, true)) return 0;
  const k = clue.length, S = k + 1;
  const total = prefc[n * S + k];
  fillCnt.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (pz[e] - pz[s] !== 0) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : (line[s - 1] !== 1 ? prefc[(s - 1) * S + j] : 0);
      const suf = e === n ? ((k - j - 1) === 0 ? 1 : 0) : (line[e] !== 1 ? suffc[(e + 1) * S + (k - j - 1)] : 0);
      const ways = pre * suf;
      if (ways > 0) for (let q = s; q < e; q++) { const v = fillCnt[q] + ways; fillCnt[q] = v > CAP ? CAP : v; }
    }
  }
  return total;
}

interface Puz { W: number; H: number; rows: number[][]; cols: number[][]; }

class Solver {
  W: number; H: number; rows: number[][]; cols: number[][];
  work = 0; budget: number;
  canF = new Uint8Array(MAXN); canE = new Uint8Array(MAXN);
  chg = new Int32Array(MAXN);
  ur = new Int32Array(MAXN); uc = new Int32Array(MAXN);
  constructor(p: Puz, budget: number) {
    this.W = p.W; this.H = p.H; this.rows = p.rows; this.cols = p.cols;
    this.budget = budget;
  }
  readLine(g: Int8Array, id: number): number {
    const { W, H } = this;
    if (id < H) { const y = id; for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x]; return W; }
    const x = id - H;
    for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
    return H;
  }
  clue(id: number): number[] { return id < this.H ? this.rows[id] : this.cols[id - this.H]; }
  solveLine(g: Int8Array, id: number): number {
    this.work++;
    const n = this.readLine(g, id);
    if (!linePoss(lineBuf, n, this.clue(id), this.canF, this.canE)) return -1;
    let m = 0;
    if (id < this.H) {
      const y = id, base = y * this.W;
      for (let x = 0; x < n; x++) {
        if (g[base + x] !== -1) continue;
        if (this.canF[x] && !this.canE[x]) { g[base + x] = 1; this.chg[m++] = x; }
        else if (this.canE[x] && !this.canF[x]) { g[base + x] = 0; this.chg[m++] = x; }
        else if (!this.canF[x] && !this.canE[x]) return -1;
      }
    } else {
      const x = id - this.H;
      for (let y = 0; y < n; y++) {
        if (g[y * this.W + x] !== -1) continue;
        if (this.canF[y] && !this.canE[y]) { g[y * this.W + x] = 1; this.chg[m++] = y; }
        else if (this.canE[y] && !this.canF[y]) { g[y * this.W + x] = 0; this.chg[m++] = y; }
        else if (!this.canF[y] && !this.canE[y]) return -1;
      }
    }
    return m;
  }
  propagate(g: Int8Array, q: number[]): boolean {
    const { H, W } = this;
    const inq = new Uint8Array(H + W);
    for (const id of q) inq[id] = 1;
    let head = 0;
    while (head < q.length) {
      if (this.work >= this.budget) return false;
      const id = q[head++]; inq[id] = 0;
      const m = this.solveLine(g, id);
      if (m === -1) return false;
      if (m > 0) {
        if (id < H) {
          for (let i = 0; i < m; i++) { const c = H + this.chg[i]; if (!inq[c]) { inq[c] = 1; q.push(c); } }
        } else {
          for (let i = 0; i < m; i++) { const r = this.chg[i]; if (!inq[r]) { inq[r] = 1; q.push(r); } }
        }
      }
    }
    return true;
  }
  solved(g: Int8Array): boolean {
    for (let i = 0; i < g.length; i++) if (g[i] === -1) return false;
    return true;
  }
  probe(g: Int8Array): boolean {
    const { W, H } = this;
    let changedAny = true, passes = 0;
    while (changedAny && passes++ < 1000) {
      changedAny = false;
      let fixedPass = 0, unk = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === -1) unk++;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== -1) continue;
        if (this.work >= this.budget) return false;
        const y = (i / W) | 0, x = i % W;
        let canFill = false, canEmpty = false;
        for (let v = 0; v <= 1; v++) {
          const t = g.slice();
          t[i] = v;
          if (this.propagate(t, [y, H + x])) { if (v === 1) canFill = true; else canEmpty = true; }
          if (this.work >= this.budget) return false;
        }
        if (!canFill && !canEmpty) return false;
        if (canFill !== canEmpty) {
          g[i] = canFill ? 1 : 0;
          if (!this.propagate(g, [y, H + x])) return false;
          changedAny = true; fixedPass++;
        }
      }
      // diminishing returns: probing is futile on grids where a whole pass fixes almost nothing
      if (fixedPass > 0 && fixedPass < 5 && unk > 200) return true;
    }
    return true;
  }
  pickCell(g: Int8Array): number {
    const { W, H } = this;
    this.ur.fill(0, 0, H); this.uc.fill(0, 0, W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (g[y * W + x] === -1) { this.ur[y]++; this.uc[x]++; }
    let best = -1, bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      if (this.ur[y] === 0) continue;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] !== -1) continue;
        const s = this.ur[y] + this.uc[x];
        if (s < bestScore) { bestScore = s; best = y * W + x; }
      }
    }
    return best;
  }
  search(g: Int8Array, depth: number): Int8Array | null {
    if (this.work >= this.budget || depth > 600) return null;
    if (this.solved(g)) return g;
    const cell = this.pickCell(g);
    if (cell === -1) return g;
    const y = (cell / this.W) | 0, x = cell % this.W;
    for (let v = 1; v >= 0; v--) {
      const t = g.slice();
      t[cell] = v;
      if (!this.propagate(t, [y, this.H + x])) continue;
      const r = this.search(t, depth + 1);
      if (r) return r;
      if (this.work >= this.budget) return null;
    }
    return null;
  }
  run(): Int8Array {
    const g = new Int8Array(this.W * this.H).fill(-1);
    const all: number[] = [];
    for (let id = 0; id < this.H + this.W; id++) all.push(id);
    if (this.propagate(g, all)) {
      if (this.solved(g)) return g;
      if (this.probe(g)) {
        if (this.solved(g)) return g;
        const r = this.search(g, 0);
        if (r) return r;
      } else if (this.solved(g)) return g;
    }
    const out = g.slice();
    for (let y = 0; y < this.H; y++) {
      for (let x = 0; x < this.W; x++) lineBuf[x] = g[y * this.W + x];
      const saved = lineBuf.slice(0, this.W);
      const total = lineCounts(saved, this.W, this.rows[y]);
      for (let x = 0; x < this.W; x++) {
        if (out[y * this.W + x] !== -1) continue;
        out[y * this.W + x] = total > 0 && fillCnt[x] * 2 > total ? 1 : 0;
      }
    }
    return out;
  }
}

function parsePuzzle(text: string): Puz {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [], cols: number[][] = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

let remaining = 400000; // global work budget for the whole set (line solves), keeps wall time in check
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.max(1000, Math.min(60000 + 220 * p.W * p.H, remaining));
  const s = new Solver(p, budget);
  const g = s.run();
  remaining -= s.work;
  const out: string[] = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += g[y * p.W + x] === 1 ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
