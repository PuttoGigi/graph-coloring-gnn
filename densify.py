"""Add edges that keep a known valid coloring valid (planted-solution benchmark)."""
import argparse, itertools, random
import numpy as np
from coloring import read_dimacs

def densify(graph, coloring, n_edges, seed=0):
    if any(coloring[u] == coloring[v] for u, v in graph.edges):
        raise ValueError("the input coloring is not valid for this graph")
    allowed = [(u, v) for u, v in itertools.combinations(graph.nodes, 2)
               if coloring[u] != coloring[v] and not graph.has_edge(u, v)]
    if n_edges > len(allowed):
        raise ValueError(f"at most {len(allowed)} edges can be added")
    out = graph.copy()
    out.add_edges_from(random.Random(seed).sample(allowed, n_edges))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graph"); ap.add_argument("coloring"); ap.add_argument("n_edges", type=int)
    ap.add_argument("output", help="output DIMACS file")
    a = ap.parse_args()
    g = densify(read_dimacs(a.graph), np.loadtxt(a.coloring, dtype=int), a.n_edges)
    with open(a.output, "w") as f:
        f.write(f"p edge {g.number_of_nodes()} {g.number_of_edges()}\n")
        f.writelines(f"e {u + 1} {v + 1}\n" for u, v in g.edges)
