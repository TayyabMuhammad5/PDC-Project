#!/usr/bin/env python3
"""
Synthetic graphs with KNOWN triangle counts, for testing Step 2 and Step 3.
Compatible with Python 3.5 (no f-strings, no type hints, no math.comb).

  hub_stress   : H hubs, each connected to the same B bridge vertices; the first P disjoint bridge pairs are
                 joined. Triangles = H * P exactly. Every hub has the same B neighbours, so step1 sends the same
                 long list many times (step2 dedup test) and the packets are large (step3 memory-cap test).
  clique_chain : k cliques of size s; neighbouring cliques share o vertices (needs o <= s/2, so no vertex is in
                 3 cliques). Triangles = k*C(s,3) - (k-1)*C(o,3) exactly. This is a LOCALITY test, not a memory
                 stress: most edges stay inside one partition.
Writes an edge list (with '#' comment lines) and prints the exact triangle count to compare with the program.
"""
import argparse
import os
import sys


def comb(n, k):
    if k < 0 or k > n:
        return 0
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r


def clique_chain(num_cliques, size, overlap):
    if overlap < 0 or overlap >= size:
        raise ValueError("need 0 <= overlap < size")
    if num_cliques > 1 and 2 * overlap > size:
        raise ValueError("need overlap <= size/2 so that no vertex lies in three cliques (formula would be wrong)")
    step = size - overlap
    edges = set()
    max_v = 0
    for c in range(num_cliques):
        verts = list(range(c * step, c * step + size))
        max_v = max(max_v, verts[-1])
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                edges.add((verts[i], verts[j]))
    exact = num_cliques * comb(size, 3) - max(0, num_cliques - 1) * comb(overlap, 3)
    return max_v + 1, edges, exact


def hub_stress(hubs, bridges, closed_pairs):
    if closed_pairs * 2 > bridges:
        raise ValueError("closed-pairs * 2 cannot exceed bridges")
    edges = set()
    for h in range(hubs):
        for b in range(hubs, hubs + bridges):
            edges.add((h, b))
    for p in range(closed_pairs):
        edges.add((hubs + 2 * p, hubs + 2 * p + 1))
    return hubs + bridges, edges, hubs * closed_pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["hub_stress", "clique_chain"], default="hub_stress")
    ap.add_argument("--cliques", type=int, default=40)
    ap.add_argument("--size", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--hubs", type=int, default=400)
    ap.add_argument("--bridges", type=int, default=300)
    ap.add_argument("--closed-pairs", type=int, default=50)
    ap.add_argument("--out", default="datasets/mem_stress.txt")
    a = ap.parse_args()
    if a.mode == "clique_chain":
        n, edges, exact = clique_chain(a.cliques, a.size, a.overlap)
    else:
        n, edges, exact = hub_stress(a.hubs, a.bridges, a.closed_pairs)
    d = os.path.dirname(a.out)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(a.out, "w") as f:
        f.write("# Synthetic graph mode={}\n# Nodes: {} Edges: {} ExactTriangles: {}\n".format(a.mode, n, len(edges), exact))
        for u, w in sorted(edges):
            f.write("{} {}\n".format(u, w))
    print("[GENERATED] {} -> V={} E={} ExactTriangles={}".format(a.out, n, len(edges), exact))
    return 0


if __name__ == "__main__":
    sys.exit(main())
