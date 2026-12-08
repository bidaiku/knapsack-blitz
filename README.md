# 0/1 Knapsack Blitz: Fastest Solver Wins

Entry for the make.fun bounty [0/1 Knapsack Blitz: Fastest Solver Wins](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

![bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)
![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/bidaiku/knapsack-blitz/rank.svg)
![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/bidaiku/knapsack-blitz/reward.svg)

## Run

```bash
python3 main.py < input.txt
```

Input format: the first line is `T` (number of cases). Each case starts
with `N W` (item count and capacity), followed by `N` lines of
`weight value`. The program prints one line per case: the exact maximum
total value within capacity `W`.

Example input:

```text
2
4 10
3 4
4 5
5 6
6 7
3 5
2 3
3 4
4 5
```

Example output:

```text
12
7
```

## Approach

A single Python 3 standard-library program (no network) that adapts to
the shape of each case, always returning the exact optimum:

- Fast `sys.stdin.buffer` parsing and trivial-case handling (zero-weight
  items, everything fits, duplicate bundling, per-weight dominance
  pruning for very large `N`).
- Proportional value/weight instances (including subset-sum) are solved
  with a big-integer bitset DP, using the complement side when smaller.
- Capacity DP or value DP — whichever dimension is smaller — when the
  DP table is cheap, with list comprehensions as the inner loop.
- Meet-in-the-middle (Horowitz–Sahni, subsets encoded as single ints)
  for `N <= 42` with huge DP dimensions, preceded by a budgeted sparse
  Pareto-frontier DP that often finishes much sooner.
- For larger instances, a core reduction: density sort, fractional (LP)
  bound, greedy lower bound, and reduced-cost fixing of variables that
  provably cannot flip in a better solution. The remaining core is then
  solved exactly by meet-in-the-middle, DP, branch-and-bound with an
  exact integer LP bound, or the sparse frontier, chosen by core size
  and density spread. Aborted attempts always fall back to another exact
  method, so the answer is never approximate.
