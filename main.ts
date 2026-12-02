// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation to a fixed point, full probing at the root, and deterministic
// backtracking search for the smaller puzzles; for the large dense puzzles,
// where line solving settles almost nothing, simulated annealing over
// single-cell flips with a minimum-flip-distance energy. Pure TypeScript,
// no dependencies, no clock, no randomness: every decision is driven by
// deterministic work counters, fixed orders and fixed seeds, so two runs
// on the same input write byte-identical output.
//
// Cell values: 0 unknown, 1 filled, 2 empty. A puzzle is solved when every
// row and column matches its clue; any grid that does so counts.

import { lstatSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// ---------------------------------------------------------------------------
// Line solving
//
// For one line and its clue, every placement of the blocks that agrees with
// the known cells is considered. Two tables are built:
//   fwd[j][i]  - blocks 0..j-1 can be placed inside the first i cells
//   bwd[j][i]  - blocks j..k-1 can be placed inside cells i..L-1
// A cell may stay empty when some split point j leaves it between the two
// halves; it may be filled when some block covers it with both halves
// feasible on either side. Cells forced to one value in every placement are
// written to `out`. Returns false when no placement fits at all.
//
// The tables are reused scratch buffers (solving is never re-entrant), and
// results are cached per puzzle on (clue, known pattern): probing and
// search re-solve the same lines over and over, and the cache makes that
// nearly free.

const scratch = {
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  canEmpty: new Uint8Array(0),
  cover: new Int32Array(0),
};

function ensureScratch(L: number, k: number): void {
  const need = (k + 1) * (L + 1);
  if (scratch.fwd.length < need) {
    scratch.fwd = new Uint8Array(need);
    scratch.bwd = new Uint8Array(need);
  }
  if (scratch.emptyBefore.length < L + 1) {
    scratch.emptyBefore = new Int32Array(L + 1);
    scratch.filledBefore = new Int32Array(L + 1);
    scratch.cover = new Int32Array(L + 1);
  }
  if (scratch.canEmpty.length < L) scratch.canEmpty = new Uint8Array(L);
}

// The line cache: key "clue|pattern" -> solved line (a copy), or null for
// contradiction. Cleared when it grows past its cap, to bound memory.
const lineCache = new Map<string, Int8Array | null>();
const LINE_CACHE_CAP = 200_000;

function cacheKey(line: Int8Array, clue: Clue): string {
  let s = '';
  for (let i = 0; i < clue.length; i++) s += clue[i] + ',';
  s += '|';
  for (let i = 0; i < line.length; i++) s += line[i];
  return s;
}

// Forward pass: fwd[j * W + i] is 1 when blocks 0..j-1 fit inside the first
// i cells. A block either ends exactly at i (after a separator) or the
// cell i-1 is left empty.
function fillForward(
  line: Int8Array,
  clue: Clue,
  fwd: Uint8Array,
  emptyBefore: Int32Array,
  filledBefore: Int32Array,
  W: number,
): void {
  const L = line.length;
  const k = clue.length;
  const hasEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! > 0;
  const hasFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! > 0;
  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0; // no block fits in zero cells (never written by the loop below)
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && !hasEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
}

// Backward pass: bwd[j * W + i] is 1 when blocks j..k-1 fit inside cells
// i..L-1. A block either starts exactly at i (before a separator) or the
// cell i is left empty.
function fillBackward(
  line: Int8Array,
  clue: Clue,
  bwd: Uint8Array,
  emptyBefore: Int32Array,
  filledBefore: Int32Array,
  W: number,
): void {
  const L = line.length;
  const k = clue.length;
  const hasEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! > 0;
  const hasFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! > 0;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0; // blocks remain, none fit in zero cells (never written below)
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= L && !hasEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
}

function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const key = cacheKey(line, clue);
  const hit = lineCache.get(key);
  if (hit !== undefined) {
    if (hit === null) return false;
    out.set(hit);
    return true;
  }

  ensureScratch(L, k);
  const { fwd, bwd, emptyBefore, filledBefore, canEmpty, cover } = scratch;

  // Prefix counts of EMPTY and FILLED cells, for O(1) range checks.
  // Index 0 is written out explicitly: the scratch buffers are reused
  // across calls, so a stale value there would corrupt every prefix sum.
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! > 0;

  const W = L + 1;
  fillForward(line, clue, fwd, emptyBefore, filledBefore, W);
  if (fwd[k * W + L] !== 1) {
    if (lineCache.size < LINE_CACHE_CAP) lineCache.set(key, null);
    return false;
  }
  fillBackward(line, clue, bwd, emptyBefore, filledBefore, W);

  // Which cells can be empty: a split point j with both halves feasible.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  // Which cells can be filled: covered by some block whose placement is
  // feasible on both sides. A difference array marks the covered ranges.
  for (let i = 0; i <= L; i++) cover[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      cover[s] = cover[s]! + 1;
      cover[e] = cover[e]! - 1;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c]!;
    const fill = run > 0;
    const empty = canEmpty[c] === 1;
    if (!fill && !empty) {
      if (lineCache.size < LINE_CACHE_CAP) lineCache.set(key, null);
      return false;
    }
    out[c] = fill && empty ? UNKNOWN : fill ? FILLED : EMPTY;
  }
  if (lineCache.size < LINE_CACHE_CAP) lineCache.set(key, out.slice());
  return true;
}

// ---------------------------------------------------------------------------
// Work budget: every line solve costs one unit. The budget is counted in
// work, never in wall time, so the solver is deterministic.

class Budget {
  work = 0;
  limit: number;
  constructor(limit: number) {
    this.limit = limit;
  }
  spent(n: number): boolean {
    this.work += n;
    return this.work > this.limit;
  }
  get exhausted(): boolean {
    return this.work > this.limit;
  }
}

type Status = 'solved' | 'stuck' | 'contradiction';

// Line solving to a fixed point on `grid` (changed in place). Only rows and
// columns flagged dirty are re-solved; a solved line marks the crossing
// lines dirty. `seedRow`/`seedCol` restrict the first pass to the lines
// crossing one cell (used for trial propagation).
function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: Budget,
  seedRow = -1,
  seedCol = -1,
): Status {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow >= 0) {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);

  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] === 0) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (budget.spent(1)) return 'stuck';
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] === 0) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (budget.spent(1)) return 'stuck';
      if (!solveLine(colBuf, cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// Whether a grid with no unknown cell satisfies every clue.
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid, y * W, 1, W, rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!lineMatches(grid, x, W, H, cols[x]!)) return false;
  }
  return true;
}

// Whether the cells at start, start+step, ... (length n) match the clue.
function lineMatches(grid: Int8Array, start: number, step: number, n: number, clue: Clue): boolean {
  let block = 0;
  let bi = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) {
      block++;
    } else if (block > 0) {
      if (bi >= clue.length || clue[bi] !== block) return false;
      bi++;
      block = 0;
    }
  }
  if (block > 0) {
    if (bi >= clue.length || clue[bi] !== block) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Probing: try each unknown cell both ways with full propagation. A value
// that contradicts is ruled out; cells both trials agree on are kept. The
// pass repeats until a whole pass moves nothing.

function probe(puzzle: Puzzle, grid: Int8Array, budget: Budget): Status {
  let status = propagate(puzzle, grid, budget);
  if (status !== 'stuck') return status;
  const { width: W } = puzzle;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.exhausted) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      const statusA = propagate(puzzle, trialA, budget, y, x);
      if (statusA === 'solved') {
        grid.set(trialA);
        return 'solved';
      }
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      const statusB = propagate(puzzle, trialB, budget, y, x);
      if (statusB === 'solved' && statusA === 'contradiction') {
        grid.set(trialB);
        return 'solved';
      }
      if (statusA === 'contradiction' && statusB === 'contradiction') return 'contradiction';
      if (budget.exhausted) return 'stuck';
      let changed = false;
      if (statusA === 'contradiction') {
        grid.set(trialB);
        changed = true;
      } else if (statusB === 'contradiction') {
        grid.set(trialA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i]!;
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid, budget);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Backtracking search: propagate, then branch on the first unknown cell of
// the line (row or column) with the fewest unknown cells. FILLED is tried
// before EMPTY, in a fixed order. Full probing runs once, at the root.

function pickBranchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function search(puzzle: Puzzle, grid: Int8Array, budget: Budget, depth: number): boolean {
  // Probing runs at the root and one level down: it is expensive per node,
  // but it prunes the tree so aggressively that the search as a whole is
  // far cheaper. Deeper nodes rely on propagation alone.
  const status = depth <= 1 ? probe(puzzle, grid, budget) : propagate(puzzle, grid, budget);
  if (status === 'solved') return true;
  if (status === 'contradiction' || budget.exhausted) return false;
  const cell = pickBranchCell(puzzle, grid);
  if (cell < 0) return false;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    if (search(puzzle, next, budget, depth + 1)) {
      grid.set(next);
      return true;
    }
    if (budget.exhausted) return false;
  }
  return false;
}

// The minimum number of cell flips that makes a line satisfy its clue
// (a min-plus dynamic program over the blocks). Zero exactly when the line
// already satisfies its clue. Reuses scratch buffers; no allocation.
const flipScratch = {
  dp: new Int32Array(0),
  emptyPre: new Int32Array(0),
  filledPre: new Int32Array(0),
};

function minFlipDist(clue: Clue, line: Int8Array): number {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const need = (k + 1) * W;
  if (flipScratch.dp.length < need) flipScratch.dp = new Int32Array(need);
  if (flipScratch.emptyPre.length < W) {
    flipScratch.emptyPre = new Int32Array(W);
    flipScratch.filledPre = new Int32Array(W);
  }
  const { dp, emptyPre, filledPre } = flipScratch;
  emptyPre[0] = 0;
  filledPre[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPre[i + 1] = emptyPre[i]! + (line[i] === FILLED ? 1 : 0);
    filledPre[i + 1] = filledPre[i]! + (line[i] === FILLED ? 0 : 1);
  }
  for (let i = 0; i <= L; i++) dp[i] = emptyPre[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    dp[base] = 1e9; // no block fits in zero cells
    for (let i = 1; i <= L; i++) {
      let best = dp[base + i - 1]! + (emptyPre[i]! - emptyPre[i - 1]!);
      const s = i - len;
      if (s >= 0) {
        let v: number;
        if (j === 1) {
          v = dp[s]! + (filledPre[i]! - filledPre[s]!);
        } else if (s >= 1) {
          v = dp[prev + s - 1]! + (emptyPre[s]! - emptyPre[s - 1]!) + (filledPre[i]! - filledPre[s]!);
        } else {
          v = best + 1;
        }
        if (v < best) best = v;
      }
      dp[base + i] = best;
    }
  }
  return dp[k * W + L]!;
}
// Simulated annealing over single-cell flips. The energy is the sum of
// every row's and every column's minimum-flip distance to its clue, so it
// is zero exactly when the grid is a solution. Cells are picked by a
// fixed-seed generator and the temperature falls geometrically with the
// move index, so the run is fully deterministic: no clock, no Math.random.
function anneal(
  puzzle: Puzzle,
  maxMoves: number,
  seed: number,
  start: Int8Array | null,
): { grid: Int8Array; energy: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const grid = new Int8Array(W * H);
  let state = (seed >>> 0) || 1;
  const next = (): number => {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return state;
  };
  if (start !== null) {
    grid.set(start);
  } else {
    for (let y = 0; y < H; y++) {
      const placement = randomPlacement(rows[y]!, W, seed + y * 131 + 7);
      for (let x = 0; x < W; x++) grid[y * W + x] = placement[x]!;
    }
  }
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const rowEnergy = (y: number): number => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    return minFlipDist(rows[y]!, rowBuf);
  };
  const colEnergy = (x: number): number => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    return minFlipDist(cols[x]!, colBuf);
  };
  // Per-line energies, kept current so a move only recomputes the two
  // lines it touches instead of all four evaluations.
  const rowE = new Int32Array(H);
  const colE = new Int32Array(W);
  let energy = 0;
  for (let y = 0; y < H; y++) {
    rowE[y] = rowEnergy(y);
    energy += rowE[y]!;
  }
  for (let c = 0; c < W; c++) {
    colE[c] = colEnergy(c);
    energy += colE[c]!;
  }
  if (energy === 0) return { grid, energy };
  const bestGrid = grid.slice();
  let bestEnergy = energy;

  // Lines still violated, kept as swap-removable lists so each move picks
  // a cell from a line that actually needs work.
  const vRows: number[] = [];
  const vCols: number[] = [];
  const vRowPos = new Int32Array(H).fill(-1);
  const vColPos = new Int32Array(W).fill(-1);
  const setViolated = (isRow: boolean, i: number, e: number): void => {
    if (isRow) {
      if (e > 0 && vRowPos[i] === -1) {
        vRowPos[i] = vRows.length;
        vRows.push(i);
      } else if (e === 0 && vRowPos[i] !== -1) {
        const last = vRows[vRows.length - 1]!;
        vRows[vRowPos[i]!] = last;
        vRowPos[last] = vRowPos[i]!;
        vRows.pop();
        vRowPos[i] = -1;
      }
    } else {
      if (e > 0 && vColPos[i] === -1) {
        vColPos[i] = vCols.length;
        vCols.push(i);
      } else if (e === 0 && vColPos[i] !== -1) {
        const last = vCols[vCols.length - 1]!;
        vCols[vColPos[i]!] = last;
        vColPos[last] = vColPos[i]!;
        vCols.pop();
        vColPos[i] = -1;
      }
    }
  };
  for (let y = 0; y < H; y++) setViolated(true, y, rowE[y]!);
  for (let c = 0; c < W; c++) setViolated(false, c, colE[c]!);

  const t0 = 3;
  const tEnd = 0.02;
  let temp = t0;
  const decay = Math.pow(tEnd / t0, 1 / maxMoves);
  for (let move = 0; move < maxMoves; move++) {
    const total = vRows.length + vCols.length;
    if (total === 0) return { grid, energy: 0 };
    const pick = next() % total;
    let y: number;
    let x: number;
    if (pick < vRows.length) {
      y = vRows[pick]!;
      x = next() % W;
    } else {
      x = vCols[pick - vRows.length]!;
      y = next() % H;
    }
    const cell = y * W + x;
    const before = rowE[y]! + colE[x]!;
    grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
    const afterRow = rowEnergy(y);
    const afterCol = colEnergy(x);
    const delta = afterRow + afterCol - before;
    if (delta <= 0 || next() / 4294967296 < Math.exp(-delta / temp)) {
      energy += delta;
      rowE[y] = afterRow;
      colE[x] = afterCol;
      setViolated(true, y, afterRow);
      setViolated(false, x, afterCol);
      if (energy === 0) return { grid, energy };
      if (energy < bestEnergy) {
        bestEnergy = energy;
        bestGrid.set(grid);
      }
    } else {
      grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
    }
    temp *= decay;
  }
  return { grid: bestGrid, energy: bestEnergy };
}

// A deterministic starting placement: the slack of a row's clue is shared
// among its gaps by a fixed-seed generator, so each restart starts from a
// genuinely different grid while every run stays reproducible.
function randomPlacement(clue: Clue, L: number, seed: number): Int8Array {
  const out = new Int8Array(L).fill(EMPTY);
  let slack = L;
  for (let i = 0; i < clue.length; i++) slack -= clue[i]!;
  slack -= clue.length > 0 ? clue.length - 1 : 0;
  let state = (seed >>> 0) || 1;
  const next = (): number => {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return state;
  };
  let pos = 0;
  for (let j = 0; j < clue.length; j++) {
    const gapsLeft = clue.length - j + 1;
    const take = gapsLeft > 1 ? next() % (slack + 1) : slack;
    pos += take;
    slack -= take;
    const len = clue[j]!;
    for (let t = 0; t < len; t++) out[pos + t] = FILLED;
    pos += len + 1;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Solve one puzzle: exact search first (fast on the smaller tiers), then
// annealing for the large dense ones. Always returns a grid; unknown cells
// are written as empty by the caller, so the instance is always answered
// in format.
function solvePuzzle(puzzle: Puzzle, budget: Budget): Int8Array {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  lineCache.clear();
  const cells = puzzle.width * puzzle.height;
  if (cells > 2500) {
    // Large dense puzzles: line solving settles almost nothing and exact
    // search cannot finish them in budget, so anneal once within a fixed
    // move budget. (The projection search never beat annealing here, so
    // it is not spent on the large tier.)
    const r = anneal(puzzle, 200_000, 987654321, null);
    if (r.energy === 0) return r.grid;
    return grid;
  }
  // Exact search within this puzzle's share of the set budget.
  const exact = new Budget(Math.min(150_000, budget.limit - budget.work));
  const exactSolved = search(puzzle, grid, exact, 0);
  budget.work += exact.work;
  if (exactSolved) return grid;
  if (budget.exhausted) return grid;
  const r = anneal(puzzle, 100_000, 987654321, null);
  if (r.energy === 0) return r.grid;
  return grid;
}

// ---------------------------------------------------------------------------
// Input / output

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (line: string): Clue => (line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget for the whole set, in line solves. Sized so the run stays far
// inside the 60-second wall on one CPU while giving the largest puzzles room
// to search; per-puzzle caps keep one hard puzzle from starving the rest.
const TOTAL_BUDGET = 4_000_000;

const budget = new Budget(TOTAL_BUDGET);
for (const id of readdirSync(INPUT_DIR).sort()) {
  // Only instance directories hold puzzles; stray files are ignored.
  if (!lstatSync(join(INPUT_DIR, id)).isDirectory()) continue;
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  // Per-puzzle cap, scaled by size; the global budget is shared across the set.
  const perPuzzle = Math.min(1_200_000, 300_000 + cells * 120);
  const remaining = TOTAL_BUDGET - budget.work;
  const cap = Math.min(perPuzzle, Math.max(50_000, remaining));
  const local = new Budget(cap);
  const grid = solvePuzzle(puzzle, local);
  budget.work += local.work;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
