// Nonogram solver v2 — written from scratch for make.fun nonogram-solver-01.
// Algorithm: exact line solving by forward/backward DP over block placements
// (forced cells = intersection of all consistent placements), iterated to a
// fixed point with incremental dirty-line propagation, then depth-first search
// that branches on whole-line placements (the line with the fewest consistent
// placements) after placement filtering: every placement of the chosen line is
// trial-propagated, contradicting placements are eliminated, and cells all
// surviving placements agree on are fixed. Deterministic: no clock, no
// randomness; every tie broken in row-major order. Work is counted in line
// solves, never wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** Workspace reused by every line solve of one puzzle (single-threaded). */
class LineWorkspace {
  constructor(maxL, maxK) {
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.cover = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.cnt = new Float64Array((maxK + 1) * (maxL + 1));
  }
}

/**
 * Exact line solve. `line` is an Int8Array-like of 0/1/2 of length L, `clue`
 * the block lengths. Writes forced cells into `out` (0 = still unknown).
 * Returns false on contradiction. Fills ws.fwd/ws.bwd for reuse by callers
 * (placement counting / enumeration use the same tables).
 */
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, emptyBefore, filledBefore, cover, canEmpty } = ws;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no block fits in the empty prefix (workspace is reused: must reset)
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks remain but the suffix is empty (workspace is reused: must reset)
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // Cells that may stay empty: some split of the blocks around them.
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // Cells covered by at least one consistent placement of some block.
  cover.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Count consistent placements of a line, capped at cap+1 (uses ws.cnt). */
function countPlacements(line, clue, cap, ws) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, cnt } = ws;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = i > 0 && line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W + L];
}

/**
 * Enumerate consistent placements of a line (at most `limit`), as arrays of
 * block start positions. Prunes with the fwd/bwd tables solveLine just built
 * for this exact line/clue (call solveLine first).
 */
function enumPlacements(line, clue, limit, ws) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, emptyBefore } = ws;
  const W1 = L + 1;
  const W2 = L + 2;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const out = [];
  const starts = new Int32Array(k);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (line[s] === EMPTY) continue;
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

class Solver {
  constructor(puzzle, budget, opts = {}) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.budget = budget; // max line solves for this puzzle
    this.work = 0; // line solves spent
    this.nodes = 0;
    this.filterMax = opts.filterMax ?? 16; // placement-filter lines with at most this many placements
    this.branchMax = opts.branchMax ?? 64; // branch on placements up to this many
    this.probeBudget = opts.probeBudget ?? 120000; // root-probe work cap (i005 needs ~75k)
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.ws = new LineWorkspace(maxL, maxK);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
  }

  /**
   * Propagate grid to a fixed point, starting from the dirty lines given.
   * Returns 'solved' | 'stuck' | 'contradiction' | 'over' (work budget spent).
   * rowDirty/colDirty are consumed (cleared as processed).
   */
  propagate(grid, rowDirty, colDirty) {
    const { W, H, p, ws } = this;
    for (;;) {
      let more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'over';
        if (!solveLine(this.rowBuf, p.rows[y], this.rowOut, ws)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'over';
        if (!solveLine(this.colBuf, p.cols[x], this.colOut, ws)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
      if (!more) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { W, H, p } = this;
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
    for (let x = 0; x < W; x++) {
      const col = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
      if (!same(clueOf(col), p.cols[x])) return false;
    }
    return true;
  }

  lineCells(grid, isRow, idx) {
    const { W, H } = this;
    const L = isRow ? W : H;
    const line = new Int8Array(L);
    for (let i = 0; i < L; i++) line[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    return line;
  }

  /** The line with the fewest consistent placements (cap branchMax+1). */
  pickBranchLine(grid) {
    const { W, H, p, ws } = this;
    const cands = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: true, idx: y, unknown: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: false, idx: x, unknown: n });
    }
    cands.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    // Only the lines with the fewest unknowns can have few placements; scan
    // the first 24 of them and take the smallest placement count. If the
    // first three shortest lines all exceed the cap, longer lines almost
    // surely do too, so stop counting and fall back to cell branching.
    let best = null;
    let bestCount = Infinity;
    let capped = 0;
    for (const c of cands.slice(0, 24)) {
      const line = this.lineCells(grid, c.isRow, c.idx);
      const clue = c.isRow ? p.rows[c.idx] : p.cols[c.idx];
      if (++this.work > this.budget) return { over: true };
      const count = countPlacements(line, clue, this.branchMax, ws);
      if (count > this.branchMax) {
        if (++capped >= 3) break;
        continue;
      }
      if (count <= 1) continue;
      if (count < bestCount) {
        bestCount = count;
        best = { ...c, count };
        if (count <= 2) break;
      }
    }
    return { best, shortest: cands[0], over: false };
  }

  /** A grid copy with a placement (block starts) applied to one line. */
  applyPlacement(grid, isRow, idx, starts, clue) {
    const { W, H } = this;
    const g = grid.slice();
    const L = isRow ? W : H;
    const next = new Int8Array(L).fill(EMPTY);
    for (let j = 0; j < clue.length; j++) {
      for (let i = 0; i < clue[j]; i++) next[starts[j] + i] = FILLED;
    }
    for (let i = 0; i < L; i++) {
      if (isRow) g[idx * W + i] = next[i];
      else g[i * W + idx] = next[i];
    }
    return g;
  }

  /** Dirty sets for "everything crossing line (isRow, idx) changed". */
  crossDirty(isRow, idx) {
    const { W, H } = this;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    if (isRow) colDirty.fill(1);
    else rowDirty.fill(1);
    return { rowDirty, colDirty };
  }

  /**
   * Placement filtering on one line: trial-propagate every placement,
   * drop the contradicting ones, keep the survivors.
   * Returns {status: 'solved', grid} | {status: 'contradiction'} |
   * {status: 'ok', survivors: grid[]} | {status: 'over'}.
   */
  filterLine(grid, isRow, idx, placements, clue) {
    const survivors = [];
    for (const starts of placements) {
      const g = this.applyPlacement(grid, isRow, idx, starts, clue);
      const { rowDirty, colDirty } = this.crossDirty(isRow, idx);
      const st = this.propagate(g, rowDirty, colDirty);
      if (st === 'solved') return { status: 'solved', grid: g };
      if (st === 'contradiction') continue;
      if (st === 'over') return { status: 'over' };
      survivors.push(g);
    }
    if (survivors.length === 0) return { status: 'contradiction' };
    return { status: 'ok', survivors };
  }

  /**
   * Full probing on a grid at a fixed point: for each unknown cell, try both
   * values with propagation. A value that contradicts is ruled out (the other
   * is set); when neither contradicts, cells both trials agree on are set.
   * Returns 'solved' | 'stuck' | 'contradiction' | 'over' (work budget spent).
   * Probing is capped at probeLimit work: past it, it stops and returns
   * 'stuck' with the deductions it made so far (still sound). Deterministic:
   * cells scanned row-major, no clock, no randomness.
   */
  /**
   * Full probing on a grid at a fixed point: for each unknown cell, try both
   * values with propagation. A value that contradicts is ruled out (the whole
   * surviving trial grid, already at its fixed point, is adopted); when
   * neither contradicts, cells both trials agree on are set. The scan
   * continues past each fix (no restart); a new pass starts only after a full
   * pass moved something. Returns 'solved' | 'stuck' | 'contradiction' |
   * 'over' (work budget spent). Probing is capped at probeLimit work: past
   * it, it stops and returns 'stuck' with the deductions made so far (still
   * sound). Deterministic: cells scanned row-major, no clock, no randomness.
   */
  probe(grid) {
    const { W, H } = this;
    const probeLimit = this.work + this.probeBudget;
    let st = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > probeLimit) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        const trial = (value) => {
          const g = grid.slice();
          g[cell] = value;
          const rD = new Uint8Array(H);
          const cD = new Uint8Array(W);
          rD[y] = 1;
          cD[x] = 1;
          const st2 = this.propagate(g, rD, cD);
          return { grid: g, status: st2 };
        };
        const a = trial(FILLED);
        if (a.status === 'over') return 'over';
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = trial(EMPTY);
        if (b.status === 'over') return 'over';
        if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
          continue;
        }
        // Both trials stuck: fix every cell they agree on.
        let agreed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            agreed = true;
          }
        }
        if (agreed) {
          const st2 = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
          if (st2 !== 'stuck') return st2;
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  /** Depth-first search. grid is already propagated when settled=true. */
  dfs(grid, rowDirty, colDirty) {
    this.nodes++;
    const st = this.propagate(grid, rowDirty, colDirty);
    if (st === 'solved') return grid;
    if (st === 'contradiction' || st === 'over') return null;
    const { best, shortest, over } = this.pickBranchLine(grid);
    if (over) return null;
    const { W, H, p, ws } = this;
    if (best && best.count <= this.branchMax) {
      const isRow = best.isRow;
      const idx = best.idx;
      const clue = isRow ? p.rows[idx] : p.cols[idx];
      const line = this.lineCells(grid, isRow, idx);
      const out = new Int8Array(line.length);
      if (++this.work > this.budget) return null;
      if (!solveLine(line, clue, out, ws)) return null;
      const placements = enumPlacements(line, clue, this.branchMax, ws);
      if (placements.length === 0) return null;
      if (best.count <= this.filterMax) {
        // Trial-propagate every placement; eliminate contradictions.
        const f = this.filterLine(grid, isRow, idx, placements, clue);
        if (f.status === 'solved') return f.grid;
        if (f.status === 'contradiction' || f.status === 'over') return null;
        const survivors = f.survivors;
        if (survivors.length === 1) {
          const empty = { rowDirty: new Uint8Array(H), colDirty: new Uint8Array(W) };
          return this.dfs(survivors[0], empty.rowDirty, empty.colDirty);
        }
        // Fix every cell all survivors agree on; if that moves anything,
        // re-propagate from there instead of branching.
        let moved = false;
        const rD = new Uint8Array(H);
        const cD = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const v = survivors[0][i];
          if (v === UNKNOWN) continue;
          let agree = true;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s][i] !== v) { agree = false; break; }
          }
          if (agree) {
            grid[i] = v;
            rD[(i / W) | 0] = 1;
            cD[i % W] = 1;
            moved = true;
          }
        }
        if (moved) return this.dfs(grid, rD, cD);
        // No agreement: branch over the surviving (already propagated) grids.
        const empty = { rowDirty: new Uint8Array(H), colDirty: new Uint8Array(W) };
        for (const g of survivors) {
          const r = this.dfs(g, empty.rowDirty.slice(), empty.colDirty.slice());
          if (r) return r;
          if (this.work > this.budget) return null;
        }
        return null;
      }
      // Too many placements to filter: branch on them directly.
      for (const starts of placements) {
        const g = this.applyPlacement(grid, isRow, idx, starts, clue);
        const { rowDirty, colDirty } = this.crossDirty(isRow, idx);
        const r = this.dfs(g, rowDirty, colDirty);
        if (r) return r;
        if (this.work > this.budget) return null;
      }
      return null;
    }
    // No line has few placements: single-cell branching on the shortest line.
    const s = shortest;
    let cell = -1;
    if (s.isRow) {
      for (let x = 0; x < W; x++) if (grid[s.idx * W + x] === UNKNOWN) { cell = s.idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + s.idx] === UNKNOWN) { cell = y * W + s.idx; break; }
    }
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const rowDirty = new Uint8Array(H);
      const colDirty = new Uint8Array(W);
      rowDirty[(cell / W) | 0] = 1;
      colDirty[cell % W] = 1;
      const r = this.dfs(g, rowDirty, colDirty);
      if (r) return r;
      if (this.work > this.budget) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    // Full probing at the root: cheap on small puzzles, and it collapses
    // the 40-50 tier (agreement between the two trials of a cell). Bounded
    // by the same work budget. Skipped for the 60-70 tier: there it fixes
    // about one cell and only burns budget and time.
    const pst = this.W * this.H <= 2500 ? this.probe(grid) : this.propagate(grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
    if (pst === 'solved') return { grid, solved: true, work: this.work, nodes: 0 };
    if (pst === 'contradiction' || pst === 'over') return { grid, solved: false, work: this.work, nodes: 0 };
    const solved = this.dfs(grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
    return { grid: solved ?? grid, solved: solved !== null, work: this.work, nodes: this.nodes };
  }
}

/** Solve one puzzle; always returns a grid (partial if unsolved). */
function solvePuzzle(puzzle, budget, opts) {
  const s = new Solver(puzzle, budget, opts);
  return s.solve();
}

// Per-puzzle work cap by size: small puzzles need little, medium need more,
// large get the most. The global budget bounds the whole run so it always
// finishes well inside the 60 s wall (work, never the clock, is the budget).
const GLOBAL_WORK = 850000;
function puzzleCap(p) {
  const n = p.width * p.height;
  if (n <= 900) return 20000;
  if (n <= 2500) return 150000;
  return 115000;
}

/** Solve a whole set (ids sorted by puzzle size, smallest first). */
function solveSet(I, O) {
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
  puzzles.sort((a, b) => (a.p.width * a.p.height) - (b.p.width * b.p.height) || (a.id < b.id ? -1 : 1));
  let remaining = GLOBAL_WORK;
  for (const { id, p } of puzzles) {
    const budget = Math.max(0, Math.min(remaining, puzzleCap(p)));
    const r = solvePuzzle(p, budget);
    remaining = Math.max(0, remaining - r.work);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
    console.log(id, p.width + 'x' + p.height, r.solved ? 'SOLVED' : 'UNSOLVED', 'work=' + r.work, 'nodes=' + r.nodes);
  }
}

// Entry point: node /bot/main.ts (Node 22, type-stripping; plain JavaScript).
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Env overrides (local runs only): MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
solveSet(process.env.MAKEFUN_INPUT_DIR ?? '/input', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
