"""Graph coloring with a physics-inspired (Potts model) GraphSAGE network."""
import argparse, csv, random, time
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

PRESETS = {  # hyperparameters used in the original experiments
    "queen9_9": dict(colors=10, embedding=109, hidden=16, dropout=0.3257, lr=0.02636),
    "myciel6": dict(colors=7, embedding=8, hidden=22, dropout=0.2225, lr=0.01779),
}

def read_dimacs(path):
    """Read a DIMACS .col file (1-based 'e u v' lines) into a 0-based graph."""
    with open(path) as f:
        edges = [(int(p[1]) - 1, int(p[2]) - 1) for p in map(str.split, f) if p and p[0] == "e"]
    graph = nx.Graph()
    graph.add_nodes_from(sorted({n for e in edges for n in e}))
    graph.add_edges_from(edges)
    return graph

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats, hidden, colors, dropout):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden)
        self.conv2 = SAGEConv(hidden, colors)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.dropout(F.relu(self.conv1(x, edge_index)))
        return F.softmax(self.conv2(x, edge_index), dim=1)

def train(graph, cfg, seed, epochs=10_000, patience=500, tol=1e-3, device="cpu"):
    """Train one network; return (lowest number of conflicting edges, coloring)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    n = graph.number_of_nodes()
    u, v = torch.tensor(list(graph.edges), device=device).T
    edge_index = torch.stack([torch.cat([u, v]), torch.cat([v, u])])
    embed = torch.nn.Embedding(n, cfg["embedding"]).to(device)
    net = GraphSAGE(cfg["embedding"], cfg["hidden"], cfg["colors"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW([*net.parameters(), *embed.parameters()], lr=cfg["lr"], weight_decay=1e-2)
    best_cost, best, prev, stale = float("inf"), None, 1.0, 0
    for _ in range(epochs):
        probs = net(embed.weight, edge_index)
        loss = (probs[u] * probs[v]).sum()  # Potts energy on soft assignments
        coloring = probs.argmax(1)
        cost = int((coloring[u] == coloring[v]).sum())
        if cost < best_cost:
            best_cost, best = cost, coloring.cpu()
        value = loss.item()
        stale = stale + 1 if abs(value - prev) <= tol or value > prev else 0
        prev = value
        if stale >= patience:
            break
        opt.zero_grad(); loss.backward(); opt.step()
    return best_cost, best

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graph", help="DIMACS .col file")
    ap.add_argument("--preset", choices=PRESETS, required=True)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=10_000)
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--save-coloring", help="save the best coloring (one color per line)")
    a = ap.parse_args()
    graph, cfg = read_dimacs(a.graph), PRESETS[a.preset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = (float("inf"), None)
    costs = []
    with open(a.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "cost", "error", "seconds"])
        for seed in range(a.seeds):
            start = time.time()
            cost, coloring = train(graph, cfg, seed, a.epochs, device=device)
            costs.append(cost)
            best = min(best, (cost, coloring), key=lambda t: t[0])
            writer.writerow([seed, cost, cost / graph.number_of_edges(), round(time.time() - start, 1)])
            print(f"seed {seed}: {cost} conflicting edges")
    print(f"mean cost {np.mean(costs):.2f}, mean error {np.mean(costs) / graph.number_of_edges():.4%}")
    if a.save_coloring:
        np.savetxt(a.save_coloring, best[1].numpy(), fmt="%d")

if __name__ == "__main__":
    main()
