// Nonogram solver: exact line solving to a fixed point, probing on the
// most-constrained line, then depth-first search with propagation at
// every node. Single file, stdlib only. Deterministic: budgets are counted
// in work (line solves), never in wall-clock time, so two runs write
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
        if (unknown === 0) continue;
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
        if (unknown === 0) continue;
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

function solveOne(puzzle) {
  const solver = new Solver(puzzle);
  const cells = puzzle.width * puzzle.height;
  // Work budget scales with puzzle size. The floor (60k) covers the full
  // probing phase that cracks the 40-50 tier (i005 needed ~76k). The
  // 60-70 tier is capped at 90k: probing is what can crack such a puzzle,
  // and the depth-first search after a failed probe has never solved one
  // in 16 tries, so it must not burn the whole wall.
  let budget = 60000 + 15 * cells;
  if (cells > 2500) budget = Math.min(budget, 90000);
  const t0 = Date.now();
  const { solution, work, exhausted } = solver.search(budget);
  if (DEBUG) {
    console.error(
      `${puzzle.width}x${puzzle.height} work=${work} budget=${budget} ` +
        `exhausted=${exhausted} solved=${!!solution} ${Date.now() - t0}ms`,
    );
  }
  return { solution, work, exhausted };
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { solution } = solveOne(puzzle);
  const grid = solution ?? new Int8Array(puzzle.width * puzzle.height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
