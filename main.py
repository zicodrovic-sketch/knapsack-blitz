#!/usr/bin/env python3
"""Exact 0/1 knapsack batch solver (Python 3.13, standard library only).

Reads one batch file from <input_dir>/<id>.in (the only file in the input
directory) and writes one maximum value per case to <output_dir>/<id>.out.
Standard input is closed and standard output is not read, so all I/O is
through files.  Optional arguments: python3 main.py [input_dir] [output_dir]
(defaults /input and /output), which also makes local testing easy.

Method choice per case (n = usable items, weight <= W, value > 0):
  * everything fits            -> sum of values
  * n * W small                -> DP over capacities
  * n * total value small      -> DP over values (min weight per value)
  * n <= 30                    -> meet in the middle
The cheapest estimated method wins.  Every case in the bounty meets at
least one of the four bounds, so the cheapest estimate is always fast.
The DP hot loops are profiled hybrids: a plain reversed loop for small
tables, a list comprehension over zip for large ones.  Items of value 0
never change an answer and are dropped; items heavier than W can never
be used.
"""

import os
import sys
from bisect import bisect_right


def _dp_capacity(items, W):
    """0/1 knapsack DP over capacities.  dp[w] = best value with weight <= w.

    Two inner loops, picked by size (profiled locally): a plain reversed
    loop wins when W is small (no per-item allocation), while a list
    comprehension over zip(dp[wt:], dp) wins when W is large (the
    comprehension runs at C speed per cell).  Both read only the old dp
    for the transition, so each item is used at most once.
    """
    dp = [0] * (W + 1)
    if W <= 256:
        for wt, val in items:
            for w in range(W, wt - 1, -1):
                nv = dp[w - wt] + val
                if nv > dp[w]:
                    dp[w] = nv
    else:
        for wt, val in items:
            dp[wt:] = [a if a >= (c := b + val) else c
                       for a, b in zip(dp[wt:], dp)]
    return dp[W]


def _dp_value(items, W, total_v):
    """DP over values.  dp[v] = least weight achieving exactly value v."""
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    if total_v <= 256:
        for wt, val in items:
            for v in range(total_v, val - 1, -1):
                nw = dp[v - val] + wt
                if nw < dp[v]:
                    dp[v] = nw
    else:
        for wt, val in items:
            dp[val:] = [a if a <= (c := b + wt) else c
                        for a, b in zip(dp[val:], dp)]
    ans = total_v
    while dp[ans] > W:
        ans -= 1
    return ans


def _mitm(items, W):
    """Meet in the middle for n <= 30, with subset generation pruned by W."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def gen(part):
        pairs = [(0, 0)]
        for wt, val in part:
            pairs += [(w + wt, v + val) for w, v in pairs if w + wt <= W]
        return pairs

    a = gen(left)
    b = gen(right)
    b.sort()
    # Pareto frontier of the right half: increasing weight, strictly
    # increasing value.  Anything else is never the best partner.
    bw = []
    bv = []
    best = -1
    for w, v in b:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for w, v in a:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = v + bv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """items: usable (weight, value) pairs with value > 0.  Returns the optimum."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for wt, val in items:
        total_w += wt
        total_v += val
    if total_w <= W:
        return total_v
    # Cost estimates in comparable "cell" units; the cheapest method wins.
    cap_cost = n * W
    val_cost = n * total_v
    mitm_cost = 1 << (n // 2 + 1) if n <= 34 else 1 << 62
    if cap_cost <= val_cost and cap_cost <= mitm_cost:
        return _dp_capacity(items, min(W, total_w))
    if val_cost <= mitm_cost:
        return _dp_value(items, W, total_v)
    return _mitm(items, W)


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    names = os.listdir(in_dir)
    in_name = None
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        in_name = names[0]
    with open(os.path.join(in_dir, in_name), "rb") as f:
        data = list(map(int, f.read().split()))
    pos = 0
    T = data[0]
    pos = 1
    out_lines = []
    append = out_lines.append
    for _ in range(T):
        N = data[pos]
        W = data[pos + 1]
        pos += 2
        raw = data[pos:pos + 2 * N]
        pos += 2 * N
        items = [(w, v) for w, v in zip(raw[::2], raw[1::2])
                 if w <= W and v > 0]
        append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out_lines))
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
