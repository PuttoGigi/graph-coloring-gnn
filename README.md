# Graph coloring with physics-inspired graph neural networks

Unsupervised graph coloring: a two-layer GraphSAGE network is trained to minimise the energy of a Potts model, so that connected nodes receive different colors. No labelled data is needed.

Group project by Di Bartolomeo, Pozzi and Ripani. Original notebook: https://github.com/FedericaDibba/GraphColoring_DiBartolomeo_Pozzi_Ripani

## Method
- Each node gets a trainable embedding; the network outputs a probability for each color.
- Loss: sum over edges of the dot product of the two endpoint probability vectors.
- Metric: number of edges whose endpoints share a color (error = cost / number of edges).
- Each training starts from a different random seed, to study the spread of solutions.
- Planted-solution benchmark: edges are added to a solved graph without breaking the known coloring, to test the network on denser instances (`densify.py`).

The approach follows Schuetz et al., *Graph coloring with physics-inspired graph neural networks*, Phys. Rev. Research 4, 043131 (2022).

## Results on queen9_9 (81 nodes, 1056 edges, 10 colors)
From the 143 training costs saved in the original notebook (`results/queen9_9_costs.csv`): mean 10.23 conflicting edges (mean error 0.97%), best run 5.

## Usage
```bash
pip install -r requirements.txt
python coloring.py data/queen9_9.col --preset queen9_9 --seeds 50
python coloring.py data/myciel6.col --preset myciel6 --seeds 30 --save-coloring myciel6.txt
python densify.py data/myciel6.col myciel6.txt 500 data/myciel6_plus500.col
```
`densify.py` needs a coloring with zero conflicts. Instances come from the DIMACS graph coloring benchmarks and are not included; put them in `data/`.

## Limitations
- No comparison with a classical heuristic (e.g. DSATUR) yet.
- A training of 10,000 epochs took about 6 minutes in the original runs.
