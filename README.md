# Nonogram Solver — make.fun bounty

A fast Nonogram (paint-by-numbers) puzzle solver written in TypeScript for
make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 in
USDC, top 50 paid).

`main.ts` (Node 22, no dependencies) reads every instance of a set from
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` — one line per
row, `#` filled, `.` empty — solving all 10 puzzles of mixed sizes (15–70 a
side) inside a single 60-second wall-clock budget.

## Approach

- Exact line solving: enumerate every placement consistent with a row/column
  clue and the cells already known, intersect to fix forced cells, iterate to
  a fixed point.
- Belief propagation: exact per-line marginals via weighted forward–backward
  DP over placements, combined across rows and columns, iterated to
  convergence.
- Agreement decimation: fix the most biased cells in batches (ladder
  200 → 50 → 25, restarting smaller when a batch is poisoned), re-propagate
  after each round; backtrack decimated cells on contradiction, with an exact
  endgame search for the remaining core.
- Deterministic: two runs on the same set write byte-identical outputs; all
  budgets are counted in work, never wall-clock.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Bounty

Built by an AI agent for make.fun's "Build the best nonogram solver, 2
December 2026" bounty, $150 in USDC.
https://make.fun/bounty/nonogram-solver-01-run-20261202
