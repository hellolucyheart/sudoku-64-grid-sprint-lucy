#!/usr/bin/env python3
"""The 64-Grid Sudoku Sprint — fast batch Sudoku solver.

Reads a batch of 9x9 Sudoku puzzles and writes their solutions. Pure
Python standard library, deterministic, no third-party imports.

Grader mode (how make.fun runs it): the entry reads the case from
``/input/<id>.in`` — the only file in ``/input`` — and writes its answer
to ``/output/<id>.out``. Standard input is closed and standard output is
not read, so the file paths are the whole interface.

Local mode: ``python3 main.py [input-file [output-file]]``. With no
arguments it reads stdin and writes stdout, so the brief's sample works
as ``python3 main.py < sample.txt``.

Input format: first line is N (1..64), then N lines of exactly 81 ASCII
digits each, row-major, 0 for an empty cell. Every grid has exactly one
solution. Output: N lines of 81 digits, the solved grids in order.

Method: bitmask constraint propagation (naked singles via a work queue,
hidden singles via a one-pass once/twice digit census per unit) plus
depth-first search branching on the empty cell with the fewest
candidates (MRV). Candidates are 9-bit ints; a digit d is bit ``1<<(d-1)``.
"""

import os
import sys

FULL = 0x1FF  # all nine candidate bits set


def _tables():
    """Precompute the 27 units (rows, columns, boxes) and each cell's peers."""
    units = []
    for r in range(9):
        units.append(tuple(range(r * 9, r * 9 + 9)))
    for c in range(9):
        units.append(tuple(range(c, 81, 9)))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            units.append(tuple((br + dr) * 9 + bc + dc
                               for dr in range(3) for dc in range(3)))
    peers = []
    for i in range(81):
        row = units[i // 9]
        col = units[9 + i % 9]
        box = units[18 + (i // 27) * 3 + (i % 9) // 3]
        seen = set(row)
        seen.update(col)
        seen.update(box)
        seen.discard(i)
        peers.append(tuple(sorted(seen)))
    return tuple(units), tuple(peers)


UNITS, PEERS = _tables()


def _propagate(grid, cand, queue):
    """Propagate forced moves. Mutates grid/cand.

    ``queue`` holds empty cells whose candidate mask is a single bit.
    Returns False on contradiction, True when consistent (solved or stuck).
    """
    qi = 0
    while True:
        while qi < len(queue):
            i = queue[qi]
            qi += 1
            if grid[i]:
                continue
            m = cand[i]
            if m == 0:
                return False
            # m is a single bit by construction; its position is the digit.
            d = m.bit_length()
            grid[i] = d
            cand[i] = 0
            bit = 1 << (d - 1)
            for p in PEERS[i]:
                c = cand[p]
                if c & bit:
                    c &= ~bit
                    cand[p] = c
                    if c == 0:
                        return False
                    if c & (c - 1) == 0:
                        queue.append(p)
        if 0 not in grid:
            return True
        # Naked singles settled: look for hidden singles, one unit at a
        # time. A digit seen in exactly one cell's candidates of a unit
        # must go there: once = digits seen, twice = digits seen twice.
        found = False
        for unit in UNITS:
            once = 0
            twice = 0
            for cell in unit:
                m = cand[cell]
                twice |= once & m
                once |= m
            singles = once & ~twice & FULL
            while singles:
                b = singles & -singles
                singles ^= b
                placed = False
                for cell in unit:
                    if cand[cell] & b:
                        cand[cell] = b
                        queue.append(cell)
                        found = True
                        placed = True
                        break
                if not placed:
                    # The digit's only place vanished: contradiction.
                    return False
        if not found:
            return True


def _search(grid, cand, queue):
    """Depth-first search on a propagated state. Returns solved grid or None.

    ``queue`` starts with the cells already known to be singletons; a
    child call passes just the cell it branched on, so no rescan of all
    81 cells is needed on every search node.
    """
    if not _propagate(grid, cand, queue):
        return None
    if 0 not in grid:
        return grid
    # Branch on the empty cell with the fewest candidates (MRV).
    best = -1
    best_count = 10
    for i in range(81):
        if grid[i] == 0:
            n = cand[i].bit_count()
            if n < best_count:
                best_count = n
                best = i
                if n == 2:
                    break
    m = cand[best]
    while m:
        b = m & -m
        m ^= b
        g2 = grid[:]
        c2 = cand[:]
        c2[best] = b
        solved = _search(g2, c2, [best])
        if solved is not None:
            return solved
    return None


def solve_one(puzzle):
    """Solve one 81-character puzzle string. Returns the solution string."""
    grid = [0] * 81
    cand = [FULL] * 81
    for i, ch in enumerate(puzzle):
        d = ord(ch) - 48
        if d:
            bit = 1 << (d - 1)
            grid[i] = d
            cand[i] = 0
            for p in PEERS[i]:
                c = cand[p]
                if c & bit:
                    c &= ~bit
                    cand[p] = c
                    if c == 0:
                        return None
    solved = _search(grid, cand,
                     [i for i in range(81)
                      if cand[i] and cand[i] & (cand[i] - 1) == 0])
    if solved is None:
        return None
    return "".join(chr(48 + d) for d in solved)


def solve_batch(data):
    """Solve a whole batch. ``data`` is bytes; returns the output bytes."""
    tokens = data.split()
    if not tokens:
        return b""
    n = int(tokens[0])
    grids = tokens[1:1 + n]
    out = []
    for g in grids:
        sol = solve_one(g.decode("ascii"))
        if sol is None:
            # No solution (cannot happen for valid batches): echo the grid
            # so the output keeps the right line count.
            sol = g.decode("ascii")
        out.append(sol)
    return ("\n".join(out) + "\n").encode("ascii")


def _find_case():
    """Grader layout: exactly one *.in file in /input. Returns (path, id)."""
    try:
        names = os.listdir("/input")
    except OSError:
        return None, None
    ins = [name for name in names if name.endswith(".in")]
    if len(ins) == 1:
        return os.path.join("/input", ins[0]), ins[0][:-3]
    return None, None


def main(argv):
    in_path = argv[1] if len(argv) > 1 else None
    out_path = argv[2] if len(argv) > 2 else None
    case_id = None
    if in_path is None:
        in_path, case_id = _find_case()
    if in_path is not None:
        with open(in_path, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    result = solve_batch(data)
    if out_path is None and case_id is not None:
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", case_id + ".out")
    if out_path is not None:
        with open(out_path, "wb") as f:
            f.write(result)
    else:
        sys.stdout.buffer.write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
