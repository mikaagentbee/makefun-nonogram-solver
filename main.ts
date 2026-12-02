// Nonogram solver: line DP propagation + worklist cell probing + backtracking.
// Deterministic: work is budgeted by node/line-solve/test counts, never by the clock.
// Node 22, stdlib only. Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- deterministic work budgets (counts, never clock) ----
// Per-puzzle caps, plus a global cap across the set so the worst case still
// fits the 60 s wall (line solves are the dominant cost).
let lineSolves = 0; // global across the set
let puzzleLineStart = 0; // lineSolves value when the current puzzle started
let nodes = 0; // per puzzle, reset in solvePuzzle
let probeTests = 0; // global across the set
let lastPropForced = 0; // cells forced by the most recent propagate() call
const MAX_NODES_PER_PUZZLE = 2000;
const MAX_LINE_SOLVES_PER_PUZZLE = 250000;
const MAX_LINE_SOLVES_TOTAL = 1300000;
const MAX_PROBE_TESTS_TOTAL = 250000;

// ---- puzzle ----
interface Puzzle { w: number; h: number; rows: number[][]; cols: number[][]; }

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h!; r++) {
    const s = (lines[1 + r] ?? '').trim();
    rows.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  for (let c = 0; c < w!; c++) {
    const s = (lines[1 + h! + c] ?? '').trim();
    cols.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  return { w: w!, h: h!, rows, cols };
}

// ---- reusable scratch buffers (single-threaded; sized lazily) ----
let scrG2 = new Uint8Array(0);
let scrH2 = new Uint8Array(0);
let scrEmpt = new Int16Array(0);
let scrForced = new Int8Array(0);
let scrDiff = new Int16Array(0);
let scrLine = new Int8Array(0);
let scrRowDirty = new Uint8Array(0);
let scrColDirty = new Uint8Array(0);
function ensureScratch(n: number, k: number): void {
  const need = (n + 1) * (k + 1);
  if (scrG2.length < need) { scrG2 = new Uint8Array(need); scrH2 = new Uint8Array(need); }
  if (scrEmpt.length < n + 1) scrEmpt = new Int16Array(n + 1);
  if (scrForced.length < n) scrForced = new Int8Array(n);
  if (scrDiff.length < n + 1) scrDiff = new Int16Array(n + 1);
  if (scrLine.length < n) scrLine = new Int8Array(n);
  if (scrRowDirty.length < 128) { scrRowDirty = new Uint8Array(128); scrColDirty = new Uint8Array(128); }
}

// ---- line solver ----
// cells: -1 unknown, 0 empty, 1 filled. clues: block lengths.
// Returns null on contradiction, else forced values (-1 = not forced) in a
// reused buffer (valid until the next solveLine call).
// G2[i][j]: first j blocks fit in cells [0,i), every filled-known cell covered,
//   blocks separated by >= 1 empty cell. H2: mirror image.
function solveLine(cells: Int8Array, clues: number[]): Int8Array | null {
  lineSolves++;
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  ensureScratch(n, k);
  const G2 = scrG2, H2 = scrH2, empt = scrEmpt, forced = scrForced, diff = scrDiff;
  empt[0] = 0;
  for (let i = 0; i < n; i++) empt[i + 1] = empt[i] + (cells[i] === 0 ? 1 : 0);
  const blockOk = (s: number, b: number): boolean => empt[s + b] - empt[s] === 0;

  G2[0] = 1;
  for (let i = 1; i <= n; i++) {
    G2[i * W] = (cells[i - 1] !== 1 && G2[(i - 1) * W]) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== 1 && G2[(i - 1) * W + j]) v = 1;
      else {
        const b = clues[j - 1]!;
        if (i >= b && blockOk(i - b, b)) {
          if (i - b === 0 ? j - 1 === 0 : (cells[i - b - 1] !== 1 && G2[(i - b - 1) * W + j - 1])) v = 1;
        }
      }
      G2[i * W + j] = v;
    }
  }
  if (!G2[n * W + k]) return null;
  H2[n * W] = 1;
  for (let i = n - 1; i >= 0; i--) {
    H2[i * W] = (cells[i] !== 1 && H2[(i + 1) * W]) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i] !== 1 && H2[(i + 1) * W + j]) v = 1;
      else {
        const b = clues[k - j]!;
        if (i + b <= n && blockOk(i, b)) {
          if (i + b === n ? j - 1 === 0 : (cells[i + b] !== 1 && H2[(i + b + 1) * W + j - 1])) v = 1;
        }
      }
      H2[i * W + j] = v;
    }
  }
  // canFill via difference array: mark every valid block placement's range.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clues[j]!;
    for (let s = 0; s + b <= n; s++) {
      const beforeOk = s === 0 ? j === 0 : (cells[s - 1] !== 1 && G2[(s - 1) * W + j] === 1);
      if (!beforeOk || !blockOk(s, b)) continue;
      const t = s + b;
      const afterOk = t === n ? k - j - 1 === 0 : (cells[t] !== 1 && H2[(t + 1) * W + k - j - 1] === 1);
      if (!afterOk) continue;
      diff[s]++; diff[t]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const canFill = cells[p] !== 0 && run > 0;
    let canEmpty = false;
    if (cells[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (G2[p * W + j] && H2[(p + 1) * W + k - j]) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return null;
    forced[p] = canFill && !canEmpty ? 1 : (!canFill && canEmpty ? 0 : -1);
  }
  return forced;
}

// ---- propagation over the whole grid ----
// grid: Int8Array h*w, -1/0/1. Only the lines in initRows/initCols start dirty
// (default: all lines). changedRows/changedCols (optional) are filled with 1
// for every row/column that gained a forced cell. Returns 'solved' |
// 'stuck' | 'contradiction'.
type PropResult = 'solved' | 'stuck' | 'contradiction';
function propagate(
  p: Puzzle, grid: Int8Array,
  initRows: Uint8Array | null = null, initCols: Uint8Array | null = null,
  changedRows: Uint8Array | null = null, changedCols: Uint8Array | null = null,
): PropResult {
  const { w, h } = p;
  ensureScratch(Math.max(w, h), 1);
  const rowDirty = scrRowDirty;
  const colDirty = scrColDirty;
  rowDirty.fill(0, 0, h);
  colDirty.fill(0, 0, w);
  if (initRows === null && initCols === null) { rowDirty.fill(1, 0, h); colDirty.fill(1, 0, w); }
  else {
    if (initRows !== null) for (let r = 0; r < h; r++) if (initRows[r]) rowDirty[r] = 1;
    if (initCols !== null) for (let c = 0; c < w; c++) if (initCols[c]) colDirty[c] = 1;
  }
  if (changedRows !== null) changedRows.fill(0, 0, h);
  if (changedCols !== null) changedCols.fill(0, 0, w);
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) unknown++;
  lastPropForced = 0;
  const line = scrLine;
  for (;;) {
    let changed = false;
    for (let r = 0; r < h; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c]!;
      // NOTE: solve even fully-known lines: a line whose last cell was forced
      // by a perpendicular solve has never been verified itself.
      const f = solveLine(line.subarray(0, w), p.rows[r]!);
      if (f === null) return 'contradiction';
      for (let c = 0; c < w; c++) {
        if (f[c] !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = f[c]!; colDirty[c] = 1; unknown--; changed = true; lastPropForced++;
          if (changedRows !== null) changedRows[r] = 1;
          if (changedCols !== null) changedCols[c] = 1;
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c]!;
      const f = solveLine(line.subarray(0, h), p.cols[c]!);
      if (f === null) return 'contradiction';
      for (let r = 0; r < h; r++) {
        if (f[r] !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = f[r]!; rowDirty[r] = 1; unknown--; changed = true; lastPropForced++;
          if (changedRows !== null) changedRows[r] = 1;
          if (changedCols !== null) changedCols[c] = 1;
        }
      }
    }
    if (unknown === 0) return 'solved';
    if (!changed) return 'stuck';
    if (lineSolves > MAX_LINE_SOLVES_TOTAL) return 'stuck';
  }
}

// Worklist cell probing. Tests unknown cells both ways (propagation limited
// to the cell's row/column); a contradicting value forces the other one.
// queue holds cell indices to test; newly forced cells enqueue the unknown
// cells of their rows/columns. Also tracks the most constraining tested cell
// (most cells forced by its two test propagations) for branching.
// Returns 'solved' | 'done' | 'contradiction' | 'budget', plus bestCell.
function worklistProbe(
  p: Puzzle, grid: Int8Array, queue: number[],
): { result: 'solved' | 'done' | 'contradiction' | 'budget'; bestCell: number; bestValue: number } {
  const { w, h } = p;
  const inQueue = new Uint8Array(grid.length);
  for (const q of queue) inQueue[q] = 1;
  let bestCell = -1;
  let bestScore = -1;
  let bestValue = 1;
  const initRows = new Uint8Array(h);
  const initCols = new Uint8Array(w);
  const changedRows = new Uint8Array(h);
  const changedCols = new Uint8Array(w);
  let head = 0;
  while (head < queue.length) {
    if (probeTests > MAX_PROBE_TESTS_TOTAL || lineSolves > MAX_LINE_SOLVES_TOTAL) {
      return { result: 'budget', bestCell, bestValue };
    }
    const idx = queue[head++]!;
    inQueue[idx] = 0;
    if (grid[idx] !== -1) continue;
    const r = (idx / w) | 0;
    const c = idx % w;
    let contraFill = false;
    let contraEmpty = false;
    let forcedByTests = 0;
    let forcedFill = 0;
    let forcedEmpty = 0;
    let solvedCopy: Int8Array | null = null;
    for (const v of [1, 0]) {
      probeTests++;
      const copy = grid.slice();
      copy[idx] = v;
      initRows.fill(0); initCols.fill(0);
      initRows[r] = 1; initCols[c] = 1;
      const res = propagate(p, copy, initRows, initCols);
      if (res === 'contradiction') { if (v === 1) contraFill = true; else contraEmpty = true; }
      else if (res === 'solved') { solvedCopy = copy; break; }
      else {
        forcedByTests += lastPropForced;
        if (v === 1) forcedFill = lastPropForced; else forcedEmpty = lastPropForced;
      }
      if (probeTests > MAX_PROBE_TESTS_TOTAL || lineSolves > MAX_LINE_SOLVES_TOTAL) {
        return { result: 'budget', bestCell, bestValue };
      }
    }
    if (solvedCopy !== null) { grid.set(solvedCopy); return { result: 'solved', bestCell, bestValue }; }
    if (contraFill && contraEmpty) return { result: 'contradiction', bestCell, bestValue };
    if (forcedByTests > bestScore) {
      bestScore = forcedByTests; bestCell = idx;
      bestValue = forcedFill >= forcedEmpty ? 1 : 0;
    }
    let forcedVal = -1;
    if (contraFill) forcedVal = 0;
    else if (contraEmpty) forcedVal = 1;
    if (forcedVal < 0) continue;
    grid[idx] = forcedVal;
    initRows.fill(0); initCols.fill(0);
    initRows[r] = 1; initCols[c] = 1;
    const res = propagate(p, grid, initRows, initCols, changedRows, changedCols);
    if (res === 'solved') return { result: 'solved', bestCell, bestValue };
    if (res === 'contradiction') return { result: 'contradiction', bestCell, bestValue };
    // Enqueue unknown cells of every row/column that gained a forced cell.
    for (let rr = 0; rr < h; rr++) {
      if (!changedRows[rr]) continue;
      for (let cc = 0; cc < w; cc++) {
        const gi = rr * w + cc;
        if (grid[gi] === -1 && !inQueue[gi]) { queue.push(gi); inQueue[gi] = 1; }
      }
    }
    for (let cc = 0; cc < w; cc++) {
      if (!changedCols[cc]) continue;
      for (let rr = 0; rr < h; rr++) {
        const gi = rr * w + cc;
        if (grid[gi] === -1 && !inQueue[gi]) { queue.push(gi); inQueue[gi] = 1; }
      }
    }
  }
  return { result: 'done', bestCell, bestValue };
}

// DFS search. Returns true if solved (grid holds the solution).
// seedQueue: cell indices to probe first at this node (root: all unknowns;
// child: the branch row/column's unknowns).
function search(p: Puzzle, grid: Int8Array, seedQueue: number[]): boolean {
  nodes++;
  if (nodes > MAX_NODES_PER_PUZZLE || lineSolves > MAX_LINE_SOLVES_TOTAL) return false;
  const res = propagate(p, grid);
  if (res === 'solved') return true;
  if (res === 'contradiction') return false;
  const pr = worklistProbe(p, grid, seedQueue);
  if (pr.result === 'solved') return true;
  if (pr.result === 'contradiction' || pr.result === 'budget') return false;
  if (lineSolves > puzzleLineStart + MAX_LINE_SOLVES_PER_PUZZLE || lineSolves > MAX_LINE_SOLVES_TOTAL) return false;
  // Branch: most constraining cell found by probing, else first unknown of
  // the line with fewest unknowns. Try the probe-favoured value first.
  let idx = pr.bestCell;
  let firstVal = pr.bestValue;
  if (idx < 0 || grid[idx] !== -1) {
    idx = -1;
    firstVal = 1;
    const { w, h } = p;
    let bestCount = Infinity;
    for (let r = 0; r < h; r++) {
      let cnt = 0; let first = -1;
      for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) { cnt++; if (first < 0) first = r * w + c; }
      if (cnt > 0 && cnt < bestCount) { bestCount = cnt; idx = first; }
    }
    for (let c = 0; c < w; c++) {
      let cnt = 0; let first = -1;
      for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) { cnt++; if (first < 0) first = r * w + c; }
      if (cnt > 0 && cnt < bestCount) { bestCount = cnt; idx = first; }
    }
    if (idx < 0) for (let i = 0; i < grid.length; i++) if (grid[i] === -1) { idx = i; break; }
  }
  if (idx < 0) return false;
  const { w } = p;
  const br = (idx / w) | 0;
  const bc = idx % w;
  for (const v of [firstVal, 1 - firstVal]) {
    const copy = grid.slice();
    copy[idx] = v;
    // Seed the child probe with the branch row/column's unknown cells.
    const seed: number[] = [];
    for (let c = 0; c < p.w; c++) { const gi = br * p.w + c; if (copy[gi] === -1) seed.push(gi); }
    for (let r = 0; r < p.h; r++) { const gi = r * p.w + bc; if (copy[gi] === -1) seed.push(gi); }
    if (search(p, copy, seed)) { grid.set(copy); return true; }
    if (nodes > MAX_NODES_PER_PUZZLE || lineSolves > MAX_LINE_SOLVES_TOTAL) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle): Int8Array {
  nodes = 0;
  puzzleLineStart = lineSolves;
  const grid = new Int8Array(p.w * p.h).fill(-1);
  const seed: number[] = [];
  for (let i = 0; i < grid.length; i++) seed.push(i);
  const ok = search(p, grid, seed);
  if (ok && !verifyGrid(p, grid)) {
    // Safety net: search claimed solved, but an independent re-check of the
    // finished grid against every clue disagrees. Never ship a grid we know
    // is wrong; fall through to the format-valid fallback below.
    for (let i = 0; i < grid.length; i++) grid[i] = 0;
    return grid;
  }
  if (!ok) {
    // Fallback: keep whatever propagation found; unknowns become empty.
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) grid[i] = 0;
  }
  return grid;
}

// Independent verification of a finished grid: every row and column, solved
// as a fully-known line, must be feasible (i.e. match its clues exactly).
// Uses the line solver only as a checker here, not as a propagator.
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { w, h } = p;
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c]!;
    if (solveLine(line.subarray(0, w), p.rows[r]!) === null) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c]!;
    if (solveLine(line.subarray(0, h), p.cols[c]!) === null) return false;
  }
  return true;
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solvePuzzle(p);
    const outLines: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let s = '';
      for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === 1 ? '#' : '.';
      outLines.push(s);
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), outLines.join('\n') + '\n');
  }
}

main();
