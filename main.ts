// Nonogram solver v2: belief propagation + agreement decimation + exact
// endgame. Small tiers (<=2500 cells) use v1's exact line solving,
// probing and backtracking search. The 60-70 tier runs loopy belief
// propagation over the row/column factors (exact weighted line marginals
// by forward-backward DP, cavity messages so no factor double-counts the
// other), decimates the most confident cells in batches (bisection on
// failure), and hands the shrunken core to an exact search (probing +
// whole-line placement branching) once few unknowns remain — BP's tail
// fixed point can go confidently wrong, the exact search cannot. Single
// file, stdlib only. Deterministic: budgets are counted in work (line
// solves and BP sweeps), never in wall-clock time, so two runs write
// identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// ---------- puzzle parsing ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------- one line, solved exactly ----------
// Scratch workspace reused across calls (max line length 70 here, sized up).
class LineWork {
  constructor(maxL, maxK) {
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.diff = new Int32Array(maxL + 1);
  }
}

// Solves one line exactly: `line` (length L, values UNKNOWN/FILLED/EMPTY)
// against `clue` (block lengths). Writes every cell all consistent
// placements agree on into `out` (same length), leaves the rest UNKNOWN.
// Returns false when no placement is consistent (contradiction).
// DP: fwd[j][i] = first j blocks fit in [0,i); bwd[j][i] = blocks j.. fit in [i,L).
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const { emptyPref, filledPref, fwd, bwd, diff } = ws;
  // The DP tables are reused across calls: clear them, since the
  // recurrences never write the boundary cells fwd[j][0] / bwd[j][L].
  fwd.fill(0);
  bwd.fill(0);
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;

  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Cells that can be filled: mark every valid block placement with a
  // difference array, then prefix-sum.
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const canFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Whether a full line's cells match its clue exactly.
function lineMatches(buf, n, clue) {
  let bi = 0;
  let run = 0;
  for (let c = 0; c < n; c++) {
    if (buf[c] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------- whole-grid propagation + search ----------
class Solver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.ws = new LineWork(maxL, maxK);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.work = 0; // line solves spent
    this.budget = Infinity;
    this.exhausted = false;
  }

  // Propagate to a fixed point on `grid` (in place). Only the lines marked
  // dirty are re-solved; seedRows/seedCols list them (null = all lines).
  // Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(grid, seedRows = null, seedCols = null) {
    const { W, H, p, ws, rowBuf, rowOut, colBuf, colOut, rowDirty, colDirty } = this;
    if (seedRows === null) rowDirty.fill(1);
    else {
      rowDirty.fill(0);
      for (const y of seedRows) rowDirty[y] = 1;
    }
    if (seedCols === null) colDirty.fill(1);
    else {
      colDirty.fill(0);
      for (const x of seedCols) colDirty[x] = 1;
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        // A full line is never re-solved, so verify it: its last cell may
        // have been set by a column, leaving it full but against its clue.
        // Skipping this check returns 'solved' for an invalid grid.
        if (unknown === 0) {
          if (!lineMatches(rowBuf, W, p.rows[y])) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        if (!solveLine(rowBuf, p.rows[y], rowOut, ws)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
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
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(colBuf, H, p.cols[x])) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        if (!solveLine(colBuf, p.cols[x], colOut, ws)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    // Safety net: a grid with no unknown cell is a solution only if every
    // line matches its clue (the in-loop checks above should already
    // guarantee this, but never report 'solved' unverified).
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (!lineMatches(rowBuf, W, p.rows[y])) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!lineMatches(colBuf, H, p.cols[x])) return 'contradiction';
    }
    return 'solved';
  }

  // Line statistics: for every row and column, the count of unknown cells
  // and the first unknown cell. Returns {kind: 'row'|'col', index, count,
  // first} for the line with the fewest unknowns (> 0), or null when full.
  bestLine(grid) {
    const { W, H } = this;
    let best = null;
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
        best = { kind: 'row', index: y, count: n, first };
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
        best = { kind: 'col', index: x, count: n, first };
      }
    }
    return best;
  }

  // Trial: copy `grid`, set `cell` to `value`, propagate from that cell's
  // row/column. Returns {grid, status}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const status = this.propagate(g, [(cell / this.W) | 0], [cell % this.W]);
    return { grid: g, status };
  }

  // All placements of one line's blocks consistent with its known cells,
  // as full line assignments (FILLED in blocks, EMPTY elsewhere), in
  // deterministic order. Returns null when there are more than `cap`
  // (the line is too unconstrained to branch on whole).
  enumeratePlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const { emptyPref, filledPref } = this.ws;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const minTail = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minTail[j] = clue[j] + (j + 1 < k ? 1 : 0) + minTail[j + 1];
    const placements = [];
    const cur = new Int8Array(L).fill(EMPTY);
    const rec = (j, pos, end) => {
      if (placements.length > cap) return;
      if (j === k) {
        if (filledPref[L] - filledPref[end] === 0) placements.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len + minTail[j + 1] <= L; s++) {
        if (j > 0 && line[s - 1] === FILLED) continue; // left separator is known filled
        if (filledPref[s] - filledPref[pos] > 0) break; // gap holds a known filled cell
        if (emptyPref[s + len] - emptyPref[s] > 0) continue; // block covers a known empty cell
        if (j + 1 < k && line[s + len] === FILLED) continue; // right separator is known filled
        if (j + 1 === k && filledPref[L] - filledPref[s + len] > 0) continue; // tail holds a known filled cell
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        rec(j + 1, s + len + 1, s + len);
        for (let c = s; c < s + len; c++) cur[c] = EMPTY;
        if (placements.length > cap) return;
      }
    };
    rec(0, 0, 0);
    return placements.length > cap ? null : placements;
  }

  // The line's current cells as a scratch buffer (row or column).
  lineCells(grid, kind, index, buf) {
    const { W } = this;
    if (kind === 'row') {
      for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
      return W;
    }
    for (let y = 0; y < this.H; y++) buf[y] = grid[y * W + index];
    return this.H;
  }

  // Full probing: try every unknown cell both ways; a value that
  // contradicts is ruled out, cells both trials agree on are fixed.
  // Runs in rounds while a round fixes at least 10 cells (or solves).
  // Used once, at the root, where it can collapse a puzzle outright.
  // Mutates `grid`. Returns 'solved' | 'stuck' | 'contradiction'.
  probeFull(grid) {
    const N = grid.length;
    for (;;) {
      let unknownBefore = 0;
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unknownBefore++;
      if (unknownBefore === 0) return 'solved';
      let fixed = 0;
      for (let cell = 0; cell < N; cell++) {
        if (this.exhausted) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.exhausted) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          fixed++;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          fixed++;
        } else {
          let agreed = false;
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              agreed = true;
            }
          }
          if (agreed) {
            fixed++;
            const st = this.propagate(grid);
            if (st !== 'stuck') return st;
            if (this.exhausted) return 'stuck';
          }
        }
      }
      let unknownAfter = 0;
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unknownAfter++;
      if (unknownBefore - unknownAfter < 10) return 'stuck';
    }
  }

  // Probing on the most-constrained line: try each of its unknown cells
  // both ways; a value that contradicts is ruled out, cells both trials
  // agree on are fixed. Repeats while it makes progress (max 2 rounds),
  // trying at most 12 cells a round. Mutates `grid`.
  // Returns 'solved' | 'stuck' | 'contradiction'.
  probe(grid) {
    for (let round = 0; round < 2; round++) {
      const line = this.bestLine(grid);
      if (!line || line.count > 16) return 'stuck';
      const { W } = this;
      // Collect the line's unknown cells in order (at most 12).
      const cells = [];
      if (line.kind === 'row') {
        for (let x = 0; x < W && cells.length < 12; x++) if (grid[line.index * W + x] === UNKNOWN) cells.push(line.index * W + x);
      } else {
        for (let y = 0; y < this.H && cells.length < 12; y++) if (grid[y * W + line.index] === UNKNOWN) cells.push(y * W + line.index);
      }
      let changed = false;
      for (const cell of cells) {
        if (this.exhausted) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.exhausted) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          // Both trials stuck: keep what they agree on.
          let agreed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              agreed = true;
            }
          }
          if (agreed) {
            changed = true;
            const st = this.propagate(grid);
            if (st !== 'stuck') return st;
            if (this.exhausted) return 'stuck';
          }
        }
      }
      if (!changed) return 'stuck';
      const st = this.propagate(grid);
      if (st !== 'stuck') return st;
      if (this.exhausted) return 'stuck';
    }
    return 'stuck';
  }

  // Depth-first search with propagation (and probing) at every node.
  // Returns the solved grid, or null when the work budget runs out.
  search(budget) {
    this.work = 0;
    this.budget = budget;
    this.exhausted = false;
    const start = new Int8Array(this.W * this.H);
    // Root: propagate, then one adaptive full-probing phase.
    let status = this.propagate(start);
    if (status === 'solved') return { solution: start, work: this.work, exhausted: false };
    if (status !== 'contradiction') {
      status = this.probeFull(start);
      if (status === 'solved') return { solution: start, work: this.work, exhausted: this.exhausted };
      if (status === 'contradiction') return { solution: null, work: this.work, exhausted: this.exhausted };
    }
    if (this.exhausted) return { solution: null, work: this.work, exhausted: true };
    const allCols = Array.from({ length: this.W }, (_, x) => x);
    const allRows = Array.from({ length: this.H }, (_, y) => y);
    const visit = (grid, seedRows, seedCols) => {
      if (this.exhausted) return null;
      let status = this.propagate(grid, seedRows, seedCols);
      if (this.exhausted) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      status = this.probe(grid);
      if (this.exhausted) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      const line = this.bestLine(grid);
      if (!line) return null; // should not happen: propagate said stuck
      // Branch on the whole line when it has few placements: each branch
      // fixes the entire line at once. Otherwise fall back to one cell.
      const buf = line.kind === 'row' ? this.rowBuf : this.colBuf;
      const n = this.lineCells(grid, line.kind, line.index, buf);
      const clue = line.kind === 'row' ? this.p.rows[line.index] : this.p.cols[line.index];
      const placements = this.enumeratePlacements(buf.subarray(0, n), clue, 512);
      if (placements && placements.length >= 2) {
        for (const pl of placements) {
          const g = grid.slice();
          if (line.kind === 'row') {
            for (let x = 0; x < this.W; x++) g[line.index * this.W + x] = pl[x];
            const sol = visit(g, [line.index], allCols);
            if (sol) return sol;
          } else {
            for (let y = 0; y < this.H; y++) g[y * this.W + line.index] = pl[y];
            const sol = visit(g, allRows, [line.index]);
            if (sol) return sol;
          }
          if (this.exhausted) return null;
        }
        return null;
      }
      const cell = line.first;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const sol = visit(g, [(cell / this.W) | 0], [cell % this.W]);
        if (sol) return sol;
        if (this.exhausted) return null;
      }
      return null;
    };
    const sol = visit(start, null, null);
    return { solution: sol, work: this.work, exhausted: this.exhausted };
  }
  // Depth-first search from a given (propagated) grid, with probing at
  // every node and whole-line placement branching. Used as the endgame
  // when BP decimation has shrunk the puzzle to a small unknown core.
  // Returns {solution, exhausted}. Does not reset this.work (the caller
  // counts it); uses this.budget as a deadline on this.work.
  searchFrom(grid, budget) {
    const startWork = this.work;
    this.budget = startWork + budget;
    this.exhausted = false;
    const allCols = Array.from({ length: this.W }, (_, x) => x);
    const allRows = Array.from({ length: this.H }, (_, y) => y);
    const visit = (grid, seedRows, seedCols) => {
      if (this.exhausted) return null;
      let status = this.propagate(grid, seedRows, seedCols);
      if (this.exhausted) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      status = this.probe(grid);
      if (this.exhausted) return null;
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      const line = this.bestLine(grid);
      if (!line) return null;
      const buf = line.kind === 'row' ? this.rowBuf : this.colBuf;
      const n = this.lineCells(grid, line.kind, line.index, buf);
      const clue = line.kind === 'row' ? this.p.rows[line.index] : this.p.cols[line.index];
      const placements = this.enumeratePlacements(buf.subarray(0, n), clue, 512);
      if (placements && placements.length >= 2) {
        for (const pl of placements) {
          const g = grid.slice();
          if (line.kind === 'row') {
            for (let x = 0; x < this.W; x++) g[line.index * this.W + x] = pl[x];
            const sol = visit(g, [line.index], allCols);
            if (sol) return sol;
          } else {
            for (let y = 0; y < this.H; y++) g[y * this.W + line.index] = pl[y];
            const sol = visit(g, allRows, [line.index]);
            if (sol) return sol;
          }
          if (this.exhausted) return null;
        }
        return null;
      }
      const cell = line.first;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const sol = visit(g, [(cell / this.W) | 0], [cell % this.W]);
        if (sol) return sol;
        if (this.exhausted) return null;
      }
      return null;
    };
    const sol = visit(grid, null, null);
    const exhausted = this.exhausted;
    this.budget = Infinity;
    this.exhausted = false;
    return { solution: sol, exhausted };
  }

}

// ---------- belief propagation: weighted line marginals ----------
// For one line of length L with clue blocks, and per-cell weights wF/wE
// (from the perpendicular factor's messages, folded with known cells),
// compute pF[c] = P(cell c filled | clue, weights) over all consistent
// placements, via forward-backward DP in doubles with per-row rescaling
// (log-scale factors tracked so the marginal sums stay exact).
class MargWork {
  constructor(maxL, maxK) {
    const W = maxL + 1;
    this.W = W;
    this.fwd = new Float64Array((maxK + 1) * W);
    this.bwd = new Float64Array((maxK + 1) * W);
    this.logSF = new Float64Array(maxK + 1);
    this.logSB = new Float64Array(maxK + 1);
    this.expF = new Float64Array(maxK + 1);
    this.expE = new Float64Array(maxK + 1);
    this.logWF = new Float64Array(maxL);
    this.logPrefF = new Float64Array(maxL + 1);
    this.zeroF = new Int32Array(maxL + 1);
    this.blkW = new Float64Array(maxK * W);
    this.diff = new Float64Array(maxL + 1);
    this.fillW = new Float64Array(maxL);
    this.emptyW = new Float64Array(maxL);
    this.wF = new Float64Array(maxL);
    this.wE = new Float64Array(maxL);
  }
}

// out[c] gets P(cell c filled). Returns false when no placement is consistent.
function lineMarginals(L, clue, wF, wE, out, mw) {
  const k = clue.length;
  const W = mw.W;
  const { fwd, bwd, logSF, logSB, expF, expE, logWF, logPrefF, zeroF, blkW, diff, fillW, emptyW } = mw;
  // logPrefF sums log wF, skipping exact zeros (tracked in zeroF): a block
  // holding a zero-weight cell has weight 0, never NaN from -Inf - -Inf.
  logPrefF[0] = 0;
  zeroF[0] = 0;
  for (let c = 0; c < L; c++) {
    if (wF[c] > 0) {
      logWF[c] = Math.log(wF[c]);
      logPrefF[c + 1] = logPrefF[c] + logWF[c];
      zeroF[c + 1] = zeroF[c];
    } else {
      logWF[c] = 0;
      logPrefF[c + 1] = logPrefF[c];
      zeroF[c + 1] = zeroF[c] + 1;
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W;
    for (let s = 0; s + len <= L; s++) {
      blkW[base + s] =
        zeroF[s + len] - zeroF[s] > 0 ? 0 : Math.exp(logPrefF[s + len] - logPrefF[s]);
    }
  }
  // fwd[j][i]: weight of first j blocks in [0,i), rest empty.
  fwd.fill(0, 0, (k + 1) * W);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * wE[i - 1];
  let m = 0;
  for (let i = 0; i <= L; i++) if (fwd[i] > m) m = fwd[i];
  if (m === 0) logSF[0] = -Infinity;
  else {
    for (let i = 0; i <= L; i++) fwd[i] /= m;
    logSF[0] = Math.log(m);
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prevScale = Math.exp(logSF[j - 1]);
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        let cross;
        if (j === 1) cross = fwd[s];
        else if (s >= 1) cross = fwd[(j - 1) * W + s - 1] * wE[s - 1];
        else cross = 0;
        if (cross !== 0) v += cross * prevScale * blkW[(j - 1) * W + s];
      }
      fwd[base + i] = v;
    }
    m = 0;
    for (let i = 0; i <= L; i++) if (fwd[base + i] > m) m = fwd[base + i];
    if (m === 0) logSF[j] = -Infinity;
    else {
      for (let i = 0; i <= L; i++) fwd[base + i] /= m;
      logSF[j] = Math.log(m);
    }
  }
  if (fwd[k * W + L] === 0) return false;
  // bwd[j][i]: weight of blocks j.. in [i,L), rest empty.
  bwd.fill(0, 0, (k + 1) * W);
  bwd[k * W + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W + i] = bwd[k * W + i + 1] * wE[i];
  m = 0;
  for (let i = 0; i <= L; i++) if (bwd[k * W + i] > m) m = bwd[k * W + i];
  if (m === 0) logSB[k] = -Infinity;
  else {
    for (let i = 0; i <= L; i++) bwd[k * W + i] /= m;
    logSB[k] = Math.log(m);
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const nextScale = Math.exp(logSB[j + 1]);
    for (let i = L - 1; i >= 0; i--) {
      let v = wE[i] * bwd[base + i + 1];
      const e = i + len;
      if (e <= L) {
        let cross;
        if (j === k - 1) cross = bwd[k * W + e];
        else if (e < L) cross = bwd[(j + 1) * W + e + 1] * wE[e];
        else cross = 0;
        if (cross !== 0) v += cross * nextScale * blkW[j * W + i];
      }
      bwd[base + i] = v;
    }
    m = 0;
    for (let i = 0; i <= L; i++) if (bwd[base + i] > m) m = bwd[base + i];
    if (m === 0) logSB[j] = -Infinity;
    else {
      for (let i = 0; i <= L; i++) bwd[base + i] /= m;
      logSB[j] = Math.log(m);
    }
  }
  if (bwd[0] === 0) return false;
  let smax = -Infinity;
  for (let j = 0; j <= k; j++) {
    const a = logSF[j] + logSB[j];
    if (a > smax) smax = a;
    if (j < k) {
      const b = logSF[j] + logSB[j + 1];
      if (b > smax) smax = b;
    }
  }
  for (let j = 0; j <= k; j++) {
    expE[j] = Math.exp(logSF[j] + logSB[j] - smax);
    if (j < k) expF[j] = Math.exp(logSF[j] + logSB[j + 1] - smax);
  }
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const ef = expF[j];
    if (ef === 0) continue;
    for (let s = 0; s + len <= L; s++) {
      const bw = blkW[j * W + s];
      if (bw === 0) continue;
      let fl;
      if (j === 0) fl = fwd[s];
      else {
        if (s < 1) continue;
        fl = fwd[j * W + s - 1] * wE[s - 1];
      }
      if (fl === 0) continue;
      const e = s + len;
      let br;
      if (j === k - 1) br = bwd[k * W + e];
      else {
        if (e >= L) continue;
        br = bwd[(j + 1) * W + e + 1] * wE[e];
      }
      if (br === 0) continue;
      const term = fl * bw * br * ef;
      if (term > 0) {
        diff[s] += term;
        diff[e] -= term;
      }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    fillW[c] = run;
  }
  for (let c = 0; c < L; c++) {
    let ew = 0;
    const we = wE[c];
    if (we !== 0) {
      for (let j = 0; j <= k; j++) {
        const ej = expE[j];
        if (ej === 0) continue;
        const f = fwd[j * W + c];
        if (f === 0) continue;
        const b = bwd[j * W + c + 1];
        if (b === 0) continue;
        ew += f * b * ej;
      }
      ew *= we;
    }
    emptyW[c] = ew;
  }
  for (let c = 0; c < L; c++) {
    const tot = fillW[c] + emptyW[c];
    if (tot === 0) return false;
    // Cavity marginal: divide the cell's own weight out, so the message
    // this line sends to cell c does not include the perpendicular factor's
    // message to c. Including it double-counts that message in the belief
    // (once inside this message, once directly) and runs BP away to 0/1.
    if (wF[c] === 0) out[c] = 0;
    else if (wE[c] === 0) out[c] = 1;
    else {
      const sf = fillW[c] / wF[c];
      const se = emptyW[c] / wE[c];
      out[c] = sf / (sf + se);
    }
  }
  return true;
}

const EPS = 1e-3; // message clamp: keeps block products (<=70 cells) above 1e-210

class BP {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    const N = this.W * this.H;
    this.mR = new Float64Array(N).fill(0.5);
    this.mC = new Float64Array(N).fill(0.5);
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.mw = new MargWork(maxL, maxK);
    this.pF = new Float64Array(maxL);
    this.belief = new Float64Array(N);
    this.sweeps = 0;
    this.damp = 0.5;
  }

  buildWeights(grid, kind, index, wF, wE) {
    const { W, H, mR, mC } = this;
    if (kind === 'row') {
      for (let x = 0; x < W; x++) {
        const i = index * W + x;
        const g = grid[i];
        if (g === FILLED) {
          wF[x] = 1;
          wE[x] = 0;
        } else if (g === EMPTY) {
          wF[x] = 0;
          wE[x] = 1;
        } else {
          let q = mC[i];
          if (q < EPS) q = EPS;
          else if (q > 1 - EPS) q = 1 - EPS;
          wF[x] = q;
          wE[x] = 1 - q;
        }
      }
      return W;
    }
    for (let y = 0; y < H; y++) {
      const i = y * W + index;
      const g = grid[i];
      if (g === FILLED) {
        wF[y] = 1;
        wE[y] = 0;
      } else if (g === EMPTY) {
        wF[y] = 0;
        wE[y] = 1;
      } else {
        let q = mR[i];
        if (q < EPS) q = EPS;
        else if (q > 1 - EPS) q = 1 - EPS;
        wF[y] = q;
        wE[y] = 1 - q;
      }
    }
    return H;
  }

  sweep(grid) {
    const { W, H, p, mw, pF, mR, mC, damp } = this;
    let maxD = 0;
    const wF = mw.wF;
    const wE = mw.wE;
    for (let y = 0; y < H; y++) {
      this.buildWeights(grid, 'row', y, wF, wE);
      if (!lineMarginals(W, p.rows[y], wF, wE, pF, mw)) return { contradiction: true, maxD };
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let nv;
        if (grid[i] === FILLED) nv = 1;
        else if (grid[i] === EMPTY) nv = 0;
        else nv = damp * pF[x] + (1 - damp) * mR[i];
        const d = Math.abs(nv - mR[i]);
        if (d > maxD) maxD = d;
        mR[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      this.buildWeights(grid, 'col', x, wF, wE);
      if (!lineMarginals(H, p.cols[x], wF, wE, pF, mw)) return { contradiction: true, maxD };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        let nv;
        if (grid[i] === FILLED) nv = 1;
        else if (grid[i] === EMPTY) nv = 0;
        else nv = damp * pF[y] + (1 - damp) * mC[i];
        const d = Math.abs(nv - mC[i]);
        if (d > maxD) maxD = d;
        mC[i] = nv;
      }
    }
    this.sweeps++;
    return { contradiction: false, maxD };
  }

  run(grid, maxSweeps, tol) {
    let r = { maxD: Infinity };
    for (let s = 0; s < maxSweeps; s++) {
      r = this.sweep(grid);
      if (r.contradiction) return { contradiction: true, sweeps: s + 1, maxD: r.maxD };
      if (r.maxD < tol) return { contradiction: false, converged: true, sweeps: s + 1, maxD: r.maxD };
    }
    return { contradiction: false, converged: false, sweeps: maxSweeps, maxD: r.maxD };
  }

  beliefs(grid) {
    const { W, H, mR, mC, belief } = this;
    for (let i = 0; i < W * H; i++) {
      const g = grid[i];
      if (g === FILLED) belief[i] = 1;
      else if (g === EMPTY) belief[i] = 0;
      else {
        const a = mR[i];
        const b = mC[i];
        const bf = a * b;
        const be = (1 - a) * (1 - b);
        belief[i] = bf / (bf + be);
      }
    }
    return belief;
  }
}

// ---------- decimation search over BP ----------
function solveBigOnce(puzzle, opts) {
  const solver = new Solver(puzzle);
  const W = puzzle.width;
  const H = puzzle.height;
  const N = W * H;
  const bp = new BP(puzzle);
  bp.damp = opts.damp;
  const budget = opts.budget;
  const work = () => solver.work + bp.sweeps * (W + H);
  const stats = { nodes: 0, backtracks: 0, maxDepth: 0, rounds: 0, endgameWork: 0, endgameTries: 0, lastEndgameFailUnk: Infinity };
  const grid0 = new Int8Array(N);
  let st = solver.propagate(grid0);
  if (st === 'solved') return { solution: grid0, work: work(), stats, bp };
  if (st === 'contradiction') return { solution: null, work: work(), stats, bp };
  const TAU = opts.tau;
  const MAXBATCH = opts.maxBatch;
  const MAXSWEEPS = opts.maxSweeps;
  const TOL = opts.tol;
  const K = opts.maxFlips;
  const log = opts.log;

  const visit = (grid, depth) => {
    if (work() > budget) return null;
    stats.nodes++;
    if (depth > stats.maxDepth) stats.maxDepth = depth;
    const r = bp.run(grid, MAXSWEEPS, TOL);
    if (r.contradiction) return null;
    if (work() > budget) return null;
    const bel = bp.beliefs(grid);
    const cands = [];
    let bestForced = null;
    let bestConf = -1;
    let unknown = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unknown++;
      const p = bel[i];
      const conf = p > 0.5 ? p : 1 - p;
      if (conf > bestConf) {
        bestConf = conf;
        bestForced = { i, p, conf };
      }
      if (conf >= TAU) {
        const a = bp.mR[i];
        const b = bp.mC[i];
        const agree = (p > 0.5 && a >= 0.9 && b >= 0.9) || (p < 0.5 && a <= 0.1 && b <= 0.1);
        if (agree) cands.push({ i, p, conf });
      }
    }
    if (unknown === 0) return null; // propagate would have said solved
    stats.rounds++;
    if (log) {
      console.error(
        `  d${depth} unk=${unknown} cands=${cands.length} bestConf=${bestConf.toFixed(3)} ` +
          `sweeps=${r.sweeps} conv=${!!r.converged} maxD=${r.maxD.toExponential(1)} work=${work()}`,
      );
    }
    // Endgame: once the unknown core is small, exact search (probing +
    // whole-line placement branching) is stronger than BP decimation,
    // whose tail fixed point can go confidently wrong (i008: 12 wrong
    // cells at confidence 1.0 in the unk=519 round). Try it first; on
    // exhaustion fall through to decimation, which shrinks the core and
    // retries the endgame smaller. A failed attempt is only retried after
    // the core shrank by >=150: retrying at nearly the same size just
    // burns the budget again (fresh1 i009: 3 x 60k at 544/482/456).
    // Capped in total work across the run.
    if (
      unknown <= opts.endgame &&
      stats.endgameWork < opts.endgameTotalCap &&
      unknown <= stats.lastEndgameFailUnk - 150
    ) {
      const w0 = solver.work;
      const eg = solver.searchFrom(grid.slice(), opts.endgameBudget);
      stats.endgameWork += solver.work - w0;
      stats.endgameTries++;
      if (eg.solution) return eg.solution;
      if (!eg.exhausted) return null; // complete search: this node is dead
      stats.lastEndgameFailUnk = unknown;
      if (work() > budget) return null;
    }
    cands.sort((x, y) => y.conf - x.conf || x.i - y.i);
    let batch;
    if (cands.length > 0) {
      batch = cands.slice(0, MAXBATCH);
    } else {
      // No confident cell: fix the most confident cells anyway (top
      // FORCED_BATCH at conf >= FORCED_MIN). One cell a level crawls; a
      // batch descends. A wrong cell is undone by bisection / backtracking.
      const all = [];
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const p = bel[i];
        all.push({ i, p, conf: p > 0.5 ? p : 1 - p });
      }
      all.sort((x, y) => y.conf - x.conf || x.i - y.i);
      batch = all.filter((c) => c.conf >= opts.forcedMin).slice(0, opts.forcedBatch);
      if (batch.length === 0) batch = [all[0]];
    }
    // Batch bisection: try the whole batch, then its top half, quarter,
    // ... down to the single most confident cell. A wrong decimation
    // hides somewhere in the batch; shrinking the batch eventually
    // excludes it, while the most confident cells (almost always right)
    // stay fixed. Single-cell flips of the least confident cells cannot
    // recover from a wrong cell in the middle of the batch.
    let size = batch.length;
    while (size >= 1) {
      const b = batch.slice(0, size);
      const rows = [...new Set(b.map((c) => (c.i / W) | 0))];
      const cols = [...new Set(b.map((c) => c.i % W))];
      const g2 = grid.slice();
      for (const c of b) g2[c.i] = c.p >= 0.5 ? FILLED : EMPTY;
      const mR2 = bp.mR.slice();
      const mC2 = bp.mC.slice();
      const s2 = solver.propagate(g2, rows, cols);
      if (s2 === 'solved') return g2;
      if (s2 === 'contradiction') {
        bp.mR.set(mR2);
        bp.mC.set(mC2);
        stats.backtracks++;
      } else if (work() > budget) {
        bp.mR.set(mR2);
        bp.mC.set(mC2);
        return null;
      } else {
        const sol = visit(g2, depth + 1);
        if (sol) return sol;
        bp.mR.set(mR2);
        bp.mC.set(mC2);
        if (work() > budget) return null;
      }
      size = Math.floor(size / 2);
    }
    return null;
  };
  const sol = visit(grid0, 0);
  return { solution: sol, work: work(), stats, bp };
}


// ---------- driver ----------
function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const lines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}


// Ladder over batch sizes: big batches descend fast while the marginals
// are reliable; when a batch size fails, restart fresh with a smaller one
// (fewer cells a batch = fewer chances to include a confidently-wrong
// cell). The attempts share one total work budget for the puzzle.
function solveBig(puzzle, opts) {
  let totalWork = 0;
  let last = null;
  for (const att of opts.attempts) {
    if (totalWork >= opts.totalBudget) break;
    const o = { ...opts, maxBatch: att.maxBatch, budget: Math.min(att.budget, opts.totalBudget - totalWork) };
    const r = solveBigOnce(puzzle, o);
    totalWork += r.work;
    last = r;
    if (r.solution) return { solution: r.solution, work: totalWork, stats: r.stats };
  }
  return { solution: null, work: totalWork, stats: last ? last.stats : null };
}

// Belief propagation + decimation + exact endgame, for the 60-70 tier.
// Work budget in line solves + BP sweeps x (W+H); ~45us a unit here, so
// 100k units is ~4.5 s a puzzle worst case. Solved puzzles stop far under.
const BIG_OPTS = {
  tau: 0.99,
  maxBatch: 200,
  maxSweeps: 12,
  damp: 0.5,
  tol: 1e-3,
  budget: 110000,
  maxFlips: 3,
  endgame: 600,
  endgameBudget: 30000,
  endgameTotalCap: 90000,
  forcedBatch: 16,
  forcedMin: 0.85,
  attempts: [
    { maxBatch: 200, budget: 110000 },
    { maxBatch: 50, budget: 80000 },
    { maxBatch: 25, budget: 190000 },
  ],
  totalBudget: 380000,
  log: false,
};
// Global big-tier work cap across the set: 450k units (~20 s here). A
// single hard puzzle may burn its 380k ladder, but later puzzles still
// get at least an 80k floor (enough for most first-attempt solves), so a
// bad set can never run the 60 s wall out. Work is deterministic, so the
// cap keeps the output deterministic too.
const BIG_GLOBAL_CAP = 450000;
const BIG_FLOOR = 80000;
let bigWorkUsed = 0;

function solveOne(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells > 2500) {
    const allowance = Math.max(BIG_FLOOR, BIG_GLOBAL_CAP - bigWorkUsed);
    const opts = { ...BIG_OPTS, totalBudget: Math.min(BIG_OPTS.totalBudget, allowance) };
    const { solution, work, stats } = solveBig(puzzle, opts);
    bigWorkUsed += work;
    if (DEBUG) {
      console.error(
        `${puzzle.width}x${puzzle.height} bp work=${work} nodes=${stats.nodes} ` +
          `backtracks=${stats.backtracks} endgameTries=${stats.endgameTries} solved=${!!solution}`,
      );
    }
    return solution;
  }
  const solver = new Solver(puzzle);
  // Work budget scales with puzzle size. The floor (60k) covers the full
  // probing phase that cracks the 40-50 tier (i005 needed ~76k).
  const budget = 60000 + 15 * cells;
  const t0 = Date.now();
  const { solution, work, exhausted } = solver.search(budget);
  if (DEBUG) {
    console.error(
      `${puzzle.width}x${puzzle.height} work=${work} budget=${budget} ` +
        `exhausted=${exhausted} solved=${!!solution} ${Date.now() - t0}ms`,
    );
  }
  return solution;
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solution = solveOne(puzzle);
  const grid = solution ?? new Int8Array(puzzle.width * puzzle.height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
