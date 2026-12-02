[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/xiaoli-fff/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/xiaoli-fff/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# nonogram-solver-20261202

A nonogram solver for the [make.fun competition](https://make.fun/bounty/nonogram-solver-01-run-20261202). One run answers all 10 puzzles of a set: it parses each `puzzle.txt`, solves the grid, and writes `solution.txt` for every instance.

The solver combines two methods. Smaller puzzles are solved exactly: every row and column is solved exactly by dynamic programming over block placements, the results are propagated to a fixed point, cells are probed both ways to rule out contradictions, and the remainder is finished by deterministic backtracking search that branches on the first unknown cell of the most constrained line. The large dense puzzles, where line solving settles almost nothing, are attacked with simulated annealing over single-cell flips, scored by the minimum-flip distance of every row and column to its clue. All budgets are counted in work (line solves and moves), never in wall time, and every choice follows a fixed order with fixed seeds, so two runs on the same input write byte-identical output.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads puzzles from `MAKEFUN_INPUT_DIR` (default `/input`) and writes answers to `MAKEFUN_OUTPUT_DIR` (default `/output`). It needs only Node 22 or later and no dependencies.
