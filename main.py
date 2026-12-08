"""Exact 0/1 knapsack solver, adaptive by instance shape.

Input (stdin):  T, then per case "N W" followed by N lines "weight value".
Output (stdout): one line per case, the maximum total value within capacity W.

Strategy per case (all exact, standard library only, no network):
  * trivial / all-fit / zero-weight handling, duplicate bundling and
    per-weight dominance pruning for very large N;
  * proportional value/weight (incl. subset-sum) via a big-int bitset DP;
  * capacity DP or value DP (whichever dimension is smaller) when the
    DP table is cheap, using list comprehensions as the inner loop;
  * meet-in-the-middle for N <= 42 when DP dimensions are huge, with a
    budgeted sparse Pareto-frontier DP attempted first (it often finishes
    far sooner on random instances);
  * otherwise a Pisinger-style core reduction: sort by density, take the
    fractional (LP) bound and a greedy lower bound, fix every variable
    whose reduced-cost penalty proves it cannot flip in a better solution,
    then solve the remaining core exactly (MITM / DP / branch-and-bound /
    sparse frontier, chosen by size and density spread).
"""

import sys
from bisect import bisect_right
from functools import cmp_to_key
from heapq import nlargest
from itertools import accumulate


def dp_capacity(items, cap):
    """DP over capacity. items: list of (w, v), 0 < w <= cap, v > 0."""
    dp = [0] * (cap + 1)
    # Descending weight shortens the zip on average.
    for w, v in sorted(items, reverse=True):
        dp = dp[:w] + [a if a >= b + v else b + v
                       for a, b in zip(dp[w:], dp)]
    return dp[cap]


def dp_value(items, cap, total_value):
    """DP over value: dp[x] = minimum weight achieving value x."""
    inf = cap + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    # Descending value shortens the zip on average.
    for v, w in sorted([(v, w) for w, v in items], reverse=True):
        dp = dp[:v] + [a if a <= b + w else b + w
                       for a, b in zip(dp[v:], dp)]
    for value in range(total_value, -1, -1):
        if dp[value] <= cap:
            return value
    return 0


def _run_dp(items, cap, total_value):
    if cap <= total_value:
        return dp_capacity(items, cap)
    return dp_value(items, cap, total_value)


def meet_in_the_middle(items, cap):
    """Horowitz-Sahni with subsets encoded as single ints (w << shift | v).

    Encoding makes enumeration a single list comprehension per item and
    lets the built-in sort order subsets by weight then value.
    """
    n = len(items)
    half = n // 2
    total_value = sum(v for _, v in items)
    shift = total_value.bit_length() + 1
    mask = (1 << shift) - 1
    # Capacity filtering during enumeration is only valid when every
    # weight is non-negative.
    filter_ok = min(items)[0] >= 0

    def enumerate_subsets(part):
        subsets = [0]
        if filter_ok and sum(w for w, _ in part) > cap:
            for w, v in part:
                delta = (w << shift) | v
                limit = (cap - w + 1) << shift
                subsets += [x + delta for x in subsets if x < limit]
        else:
            for w, v in part:
                delta = (w << shift) | v
                subsets += [x + delta for x in subsets]
        return subsets

    first = enumerate_subsets(items[:half])
    second = enumerate_subsets(items[half:])
    second.sort()
    # Pareto frontier of the second half: weights ascending, values
    # strictly increasing.
    frontier_w = []
    frontier_v = []
    append_w = frontier_w.append
    append_v = frontier_v.append
    best = -1
    for x in second:
        v = x & mask
        if v > best:
            best = v
            append_w(x >> shift)
            append_v(v)
    answer = 0
    bisect = bisect_right
    for x in first:
        w = x >> shift
        if w <= cap:
            i = bisect(frontier_w, cap - w) - 1
            if i >= 0:
                candidate = (x & mask) + frontier_v[i]
                if candidate > answer:
                    answer = candidate
    return answer


def sparse_frontier(items, cap, ops_budget):
    """Pareto-frontier DP. Returns None if the budget is exceeded.

    States are parallel lists (weights ascending, values strictly
    increasing); each item merges the frontier with its shifted copy.
    Aborts early when the frontier is clearly going to explode, so the
    caller can fall back to another exact method.
    """
    weights = [0]
    values = [0]
    ops = 0
    n = len(items)
    for index, (w, v) in enumerate(items):
        size = len(weights)
        ops += size
        if ops > ops_budget:
            return None
        if size > 6000 and size * (n - index) > 2 * ops_budget:
            return None
        new_w = []
        new_v = []
        append_w = new_w.append
        append_v = new_v.append
        i = j = 0
        best = -1
        while i < size or j < size:
            if j >= size or (i < size and weights[i] <= weights[j] + w):
                cw = weights[i]
                cv = values[i]
                i += 1
                if cw > cap:
                    break
            else:
                cw = weights[j] + w
                cv = values[j] + v
                j += 1
                if cw > cap:
                    continue
            if cv > best:
                best = cv
                if new_w and new_w[-1] == cw:
                    new_v[-1] = cv
                else:
                    append_w(cw)
                    append_v(cv)
        weights, values = new_w, new_v
    return values[-1]


def sparse_frontier_generic(items, cap, ops_budget):
    """Frontier DP without capacity pruning (negative weights present)."""
    weights = [0]
    values = [0]
    ops = 0
    for w, v in items:
        size = len(weights)
        ops += size
        if ops > ops_budget:
            return None
        new_w = []
        new_v = []
        i = j = 0
        best = -1
        while i < size or j < size:
            if j >= size or (i < size and weights[i] <= weights[j] + w):
                cw = weights[i]
                cv = values[i]
                i += 1
            else:
                cw = weights[j] + w
                cv = values[j] + v
                j += 1
            if cv > best:
                best = cv
                if new_w and new_w[-1] == cw:
                    new_v[-1] = cv
                else:
                    new_w.append(cw)
                    new_v.append(cv)
        weights, values = new_w, new_v
    i = bisect_right(weights, cap) - 1
    return values[i] if i >= 0 else 0


def bitset_best_weight(weights, cap, total_weight):
    """Subset-sum via big-int bitset; None if the bitset would be huge.

    Uses the complement (items to exclude) when that side is smaller.
    """
    excess = total_weight - cap
    complement_limit = excess + max(weights)
    if cap <= complement_limit:
        limit = cap
        complement = False
    else:
        limit = complement_limit
        complement = True
    if limit > 60_000_000:
        return None
    if len(weights) > 2000:
        counts = {}
        for w in weights:
            counts[w] = counts.get(w, 0) + 1
        bundles = []
        for w, count in counts.items():
            bundle = 1
            while count:
                take = bundle if bundle < count else count
                bundles.append(w * take)
                count -= take
                bundle <<= 1
        weights = bundles
    if len(weights) * limit > 6_000_000_000:
        return None
    bits = 1
    mask = (1 << (limit + 1)) - 1
    for w in weights:
        if w <= limit:
            bits = (bits | (bits << w)) & mask
    if not complement:
        return bits.bit_length() - 1
    shifted = bits >> excess
    lowest = (shifted & -shifted).bit_length() - 1
    return total_weight - (excess + lowest)


def branch_and_bound(items, cap, best=0, node_budget=None):
    """DFS branch-and-bound; items must be sorted by density descending.

    The bound is the fractional-knapsack (LP) bound, evaluated exactly
    with integer arithmetic via prefix sums and bisect. `best` is a lower
    bound to beat (it need not be attainable within `items`); the return
    value is max(best, optimum). Returns None if node_budget is exceeded.
    """
    result, _ = _branch_and_bound(items, cap, best, node_budget)
    return result


def _branch_and_bound(items, cap, best=0, node_budget=None, state=None):
    """Resumable branch-and-bound: (result, state); result None = paused."""
    n = len(items)
    prefix_w = [0] + list(accumulate([w for w, _ in items]))
    prefix_v = [0] + list(accumulate([v for _, v in items]))
    total_v = prefix_v[n]
    bisect = bisect_right
    if state is None:
        stack = [(0, cap, 0)]
    else:
        stack, state_best = state
        if state_best > best:
            best = state_best
    nodes = 0
    while stack:
        index, remaining, value = stack.pop()
        while True:
            nodes += 1
            if node_budget is not None and nodes > node_budget:
                stack.append((index, remaining, value))
                return None, (stack, best)
            if value > best:
                best = value
            if index >= n or value + (total_v - prefix_v[index]) <= best:
                break
            if prefix_w[n] - prefix_w[index] <= remaining:
                candidate = value + (total_v - prefix_v[index])
                if candidate > best:
                    best = candidate
                break
            # Items index..j-1 fit whole; item j is the fractional break.
            j = bisect(prefix_w, prefix_w[index] + remaining,
                       index + 1, n + 1) - 1
            whole = value + (prefix_v[j] - prefix_v[index])
            if j >= n:
                if whole > best:
                    best = whole
                break
            rem_cap = remaining - (prefix_w[j] - prefix_w[index])
            break_w, break_v = items[j]
            if whole + (rem_cap * break_v) // break_w <= best:
                break
            w, v = items[index]
            if w > remaining:
                index += 1
                continue
            # Exclude branch later; include branch now (tail recursion).
            stack.append((index + 1, remaining, value))
            index += 1
            remaining -= w
            value += v
    return best, None


def sort_by_density(items):
    """Sort by value/weight descending, exactly (float key + verification)."""
    try:
        ordered = sorted(items, key=lambda item: item[1] / item[0],
                         reverse=True)
    except OverflowError:
        ordered = None
    if ordered is not None:
        for i in range(len(ordered) - 1):
            w1, v1 = ordered[i]
            w2, v2 = ordered[i + 1]
            if v1 * w2 < v2 * w1:
                ordered = None
                break
    if ordered is None:
        ordered = sorted(
            items,
            key=cmp_to_key(lambda a, b: (b[1] * a[0] > a[1] * b[0])
                           - (b[1] * a[0] < a[1] * b[0])),
        )
    return ordered


def solve_exact(items, cap, best=0):
    """Exact optimum for filtered items (0 < w <= cap, v > 0).

    `items` must be density-sorted if branch-and-bound may run (the core
    path guarantees this; small cases never reach branch-and-bound).
    `best` is only a pruning lower bound for branch-and-bound.
    """
    n = len(items)
    if n == 0:
        return 0
    total_value = sum(v for _, v in items)
    cap_cost = n * (cap + 1)
    value_cost = n * (total_value + 1)
    dp_cost = cap_cost if cap_cost < value_cost else value_cost
    dp_dim = cap if cap_cost < value_cost else total_value

    if n <= 42:
        mitm_estimate = (1 << ((n + 1) // 2)) * 6
        if dp_cost <= mitm_estimate and dp_dim <= 20_000_000:
            return _run_dp(items, cap, total_value)
        if n >= 30:
            ordered = sort_by_density(items)
            result = branch_and_bound(ordered, cap, best,
                                      node_budget=250_000)
            if result is not None:
                return result
            result = sparse_frontier(ordered, cap, 900_000)
            if result is not None:
                return result
            return meet_in_the_middle(ordered, cap)
        return meet_in_the_middle(items, cap)

    if dp_cost <= 25_000_000 and dp_dim <= 20_000_000:
        return _run_dp(items, cap, total_value)

    # Large core with an expensive DP table: try the cheap-to-abort exact
    # methods first, in the order the density spread suggests.
    if dp_cost <= 80_000_000:
        node_budget, sparse_budget = 150_000, 1_200_000
    else:
        node_budget, sparse_budget = 800_000, 2_500_000
    try:
        density_ratio = (items[0][1] / items[0][0]) / \
                        (items[-1][1] / items[-1][0])
    except (OverflowError, ZeroDivisionError):
        density_ratio = 1.0
    order = ("sparse", "bnb") if density_ratio < 1.5 else ("bnb", "sparse")
    state = None
    for kind in order:
        if kind == "bnb":
            result, state = _branch_and_bound(items, cap, best, node_budget)
        else:
            result = sparse_frontier(items, cap, sparse_budget)
        if result is not None:
            return result
    if dp_cost <= 200_000_000 and dp_dim <= 30_000_000:
        return _run_dp(items, cap, total_value)
    # Resume the paused search instead of re-exploring its nodes.
    result, _ = _branch_and_bound(items, cap, best, None, state)
    return result


def core_reduction(items, cap):
    """Fix variables by reduced-cost penalties against the LP bound.

    Returns (lower_bound, core_items, fixed_value, core_capacity).
    Any solution beating lower_bound must respect every fixing, so the
    answer is max(lower_bound, fixed_value + optimum(core_items)).
    All comparisons are exact integer arithmetic.
    """
    ordered = sort_by_density(items)
    n = len(ordered)
    # Greedy lower bound (density order, skip what does not fit),
    # also considering the best single item.
    lower = 0
    remaining = cap
    greedy = 0
    for w, v in ordered:
        if v > lower:
            lower = v
        if w <= remaining:
            remaining -= w
            greedy += v
    if greedy > lower:
        lower = greedy

    prefix_w = [0] + list(accumulate([w for w, _ in ordered]))
    prefix_v = [0] + list(accumulate([v for _, v in ordered]))
    # Items [:break_index] fit whole; item break_index is fractional.
    # Total weight > cap is guaranteed by the caller, so break_index < n.
    break_index = bisect_right(prefix_w, cap) - 1
    break_w, break_v = ordered[break_index]
    rem = cap - prefix_w[break_index]
    prefix_value = prefix_v[break_index]
    if prefix_value + (rem * break_v) // break_w <= lower:
        return lower, [], 0, 0

    core = []
    fixed_value = 0
    fixed_weight = 0
    for i, (w, v) in enumerate(ordered):
        if i < break_index:
            # Upper bound for solutions excluding this item.
            if (prefix_value - v - lower) * break_w + \
                    (rem + w) * break_v <= 0:
                fixed_value += v
                fixed_weight += w
            else:
                core.append((w, v))
        elif i > break_index:
            # Upper bound for solutions including this item.
            if (prefix_value + v - lower) * break_w + \
                    (rem - w) * break_v <= 0:
                pass  # fixed out
            else:
                core.append((w, v))
        else:
            core.append((w, v))
    return lower, core, fixed_value, cap - fixed_weight


def solve_case(items, cap):
    base = 0
    candidates = []
    has_negative = False
    for w, v in items:
        if w <= 0 and v > 0:
            base += v
            cap -= w  # zero weight: no change; negative: frees capacity
        elif w > 0 and v > 0:
            candidates.append((w, v))
        elif w < 0 and v < 0:
            candidates.append((w, v))
            has_negative = True
        # Remaining shapes (w >= 0, v <= 0) are never worth taking.
    if cap < 0:
        return base
    if has_negative:
        if len(candidates) <= 44:
            return base + meet_in_the_middle(candidates, cap)
        result = sparse_frontier_generic(candidates, cap, 20_000_000)
        if result is not None:
            return base + result
        return base + _generic_fallback(candidates, cap)
    items = [(w, v) for w, v in candidates if w <= cap]
    if not items:
        return base
    total_weight = sum(w for w, _ in items)
    total_value = sum(v for _, v in items)
    if total_weight <= cap:
        return base + total_value
    n = len(items)
    dp_cost = n * (min(cap, total_value) + 1)

    if n <= 42:
        return base + solve_exact(items, cap)
    if dp_cost <= 3_000_000:
        return base + _run_dp(items, cap, total_value)

    # Special structures that admit much faster exact methods.
    w0, v0 = items[0]
    same_weight = same_value = proportional = True
    for w, v in items:
        if w != w0:
            same_weight = False
        if v != v0:
            same_value = False
        if v * w0 != v0 * w:
            proportional = False
        if not (same_weight or same_value or proportional):
            break
    if same_weight:
        take = cap // w0
        if take >= n:
            return base + total_value
        return base + sum(nlargest(take, [v for _, v in items]))
    if same_value:
        used = 0
        count = 0
        for w in sorted(w for w, _ in items):
            if used + w > cap:
                break
            used += w
            count += 1
        return base + count * v0
    if proportional:
        best_weight = bitset_best_weight(
            [w for w, _ in items], cap, total_weight)
        if best_weight is not None:
            return base + best_weight * v0 // w0

    # Shrink very large instances before the core reduction.
    if n > 3000:
        counts = {}
        for item in items:
            counts[item] = counts.get(item, 0) + 1
        if len(counts) * 2 < n:
            bundles = []
            for (w, v), count in counts.items():
                bundle = 1
                while count:
                    take = bundle if bundle < count else count
                    if w * take <= cap:
                        bundles.append((w * take, v * take))
                    count -= take
                    bundle <<= 1
            items = bundles
            n = len(items)
        if n > 5000 and cap < n:
            # For each weight, only the best cap//w values can ever be
            # used; the rest are dominated in count.
            by_weight = {}
            for w, v in items:
                by_weight.setdefault(w, []).append(v)
            pruned = []
            for w, values in by_weight.items():
                keep = cap // w
                if len(values) > keep:
                    values = nlargest(keep, values)
                pruned.extend((w, v) for v in values)
            items = pruned
            n = len(items)
            if sum(w for w, _ in items) <= cap:
                return base + sum(v for _, v in items)
        total_weight = sum(w for w, _ in items)
        total_value = sum(v for _, v in items)
        if total_weight <= cap:
            return base + total_value
        if n <= 42:
            return base + solve_exact(items, cap)
        if n * (min(cap, total_value) + 1) <= 3_000_000:
            return base + _run_dp(items, cap, total_value)

    lower, core, fixed_value, core_cap = core_reduction(items, cap)
    if not core:
        return base + lower
    core = [(w, v) for w, v in core if w <= core_cap]
    if not core:
        return base + lower
    core_value = solve_exact(core, core_cap, best=lower - fixed_value)
    candidate = fixed_value + core_value
    return base + (lower if lower >= candidate else candidate)


def _generic_fallback(items, cap):
    """Unbounded frontier DP for the (unexpected) negative-weight case."""
    weights = [0]
    values = [0]
    for w, v in items:
        size = len(weights)
        new_w = []
        new_v = []
        i = j = 0
        best = -1
        while i < size or j < size:
            if j >= size or (i < size and weights[i] <= weights[j] + w):
                cw, cv = weights[i], values[i]
                i += 1
            else:
                cw, cv = weights[j] + w, values[j] + v
                j += 1
            if cv > best:
                best = cv
                if new_w and new_w[-1] == cw:
                    new_v[-1] = cv
                else:
                    new_w.append(cw)
                    new_v.append(cv)
        weights, values = new_w, new_v
    i = bisect_right(weights, cap) - 1
    return values[i] if i >= 0 else 0


def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    numbers = list(map(int, data))
    pos = 1
    total = len(numbers)
    answers = []
    for _ in range(numbers[0]):
        if pos + 1 >= total:
            break
        count = numbers[pos]
        cap = numbers[pos + 1]
        pos += 2
        items = []
        append = items.append
        for _ in range(count):
            if pos + 1 >= total:
                break
            append((numbers[pos], numbers[pos + 1]))
            pos += 2
        answers.append(str(solve_case(items, cap)))
    sys.stdout.write("\n".join(answers))
    if answers:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
