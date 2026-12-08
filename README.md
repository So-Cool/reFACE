[![License](https://img.shields.io/github/license/So-Cool/reFACE)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1145/3375627.3375850-blue.svg)][face]

# reFACE

> Reimplementation of FACE
> -- *Feasible and Actionable Counterfactual Explanations* --
> introduced in [this][face] AAAI/ACM AIES research paper.

> [!NOTE]
> Note that from version 0.2 onwards the implementation diverges from how
> vanilla FACE works.

FACE explains a prediction by finding data points of the desired class that
can be reached from the explained instance along a *high-density path*
through the data.
It proceeds in three steps:

1. Build a graph over the data:
   a $k$-nearest-neighbour graph, an $\epsilon$-graph or a KDE-weighted graph.
   Edges are cheap to traverse in dense regions and expensive in sparse ones.
2. Remove infeasible edges, e.g., a change in age.
3. Return the shortest paths to points the model confidently assigns to the
   target class as counterfactual explanations.

## Installation

reFACE uses [uv] to manage Python and its dependencies.
`.python-version` pins Python 3.12;
versions 3.11, 3.12 and 3.13 are supported.

```sh
uv sync --all-extras
```

The project compiles Python bytecode at installation
(`compile-bytecode = true` in `pyproject.toml`);
`uv sync --compile-bytecode` (or `uv pip install --compile-bytecode`)
can be used to the same effect.

There are two optional extras:

* `notebook` installs Jupyter Lab to allow running the notebooks provided in
  the [`notebooks/`](notebooks) directory.
* `torch` installs PyTorch, which is used by FACE's example neural network and
  a counterfactual baseline.

## Quick start

The example network needs the `torch` extra;
any scikit-learn-style classifier with `predict_proba` works as well.

```py
from reface import FACE
from reface.data import make_toy2_data
from reface.models import MLPClassifier

X, y = make_toy2_data()
model = MLPClassifier(random_state=0).fit(X, y)

face = FACE(model, "kde", epsilon=0.5, prediction_threshold=0.75).fit(X, y)
best = face.explain(len(X) - 1, target_class=0)[0]
print(best.x, best.distance, best.path)
```

## Package layout

| Module             | Contents |
|--------------------|----------|
| `reface.data`      | Data set catalogue, download and verification; loaders; synthetic data |
| `reface.models`    | Example neural network implemented in PyTorch |
| `reface.baselines` | Baseline counterfactual generator |
| `reface.face`      | `FACE` and its building blocks: graph builders (`KNNGraph`, `RadiusGraph`), edge weights, weight transforms, density estimators (`KDEDensity`, `KNNDensity`), path solvers (`ScipyDijkstra`, `Dijkstra`), feasibility conditions (`Immutable`, `NonDecreasing`, ...); presets; `FaceConf` |
| `reface.gradient`  | Experimental gradient-based counterfactual search |
| `reface.plots`     | Plotting functions |

## Data, baselines and FACE configurations

### Data

Data sets are not part of the repository and are downloaded on demand.
Each file is validated against a reference SHA-256 checksum to ensure
reproducibility.
The following commands are available to manage the data sets:

```sh
uv run python -m reface.data status        # show download status and target dir
uv run python -m reface.data fetch adult   # download (and convert) data set
uv run python -m reface.data fetch mnist   # download a group of files
uv run python -m reface.data fetch         # download all data sets
```

The following data sets are used by this repo:

| Key                  | File                           | Source | Used by |
|----------------------|--------------------------------|--------|---------|
| `adult`              | `adult.csv`                    | UCI (converted)                                    | `06_data_exploration` |
| `german_uci`         | `german.data`                  | UCI (group `german`)                               | -- |
| `german_credit`      | `german_credit_data.csv`       | UCI, converted from `german_uci` (group `german`)  | `06_data_exploration` |
| `mnist_train_images` | `train-images-idx3-ubyte.gz`   | Official [MNIST][mnist] mirrors (group `mnist`)    | `05_visualisations`, `06_data_exploration` |
| `mnist_train_labels` | `train-labels-idx1-ubyte.gz`   | Official [MNIST][mnist] mirrors (group `mnist`)    | `05_visualisations`, `06_data_exploration` |
| `heloc_data`         | `heloc_dataset_v1.csv`         | GitHub [5teffen/FICO-xML-Challenge][g-heloc] (group `heloc`) | `06_data_exploration` |
| `heloc_dictionary`   | `heloc_data_dictionary-2.xlsx` | GitHub, optional (group `heloc`)                   | -- |

They are downloaded into `data/raw/` or `$REFACE_DATA/raw/` if the variable is
set.

### Baselines

The baseline counterfactual explainer -- implemented in `reface.baselines` --
is based on the method introduced in the
[*Counterfactual explanations without opening the black box: Automated decisions and the GDPR*][w]
paper by Wachter et al. (2017).

### FACE configurations

The following FACE implementation variants are available as *presets*:

| Preset               | Description                            |
|----------------------|----------------------------------------|
| `2019v1`             | Early implementation                   |
| `2019v2`             | Candidate implementation               |
| `2020v1`/`reference` | Reference implementation (**default**) |
| `2021v1`             | Modified implementation                |

These can be loaded via `FACE.from_preset("2019v2", ...)` like so:

```py
from reface import FACE
from reface.data import make_toy2_data
from reface.models import MLPClassifier

X, y = make_toy2_data()
model = MLPClassifier(random_state=0).fit(X, y)

face = FACE.from_preset("2019v2", model, "kde", epsilon=0.5).fit(X, y)
best = face.explain(len(X) - 1, target_class=0)[0]
print(best.x, best.distance, best.path)
```

Additionally, there are various FACE configurations exposed by
`reface.face.config`, all turned on by default:

| Option                           | `False` | `True` |
|----------------------------------|---------|--------|
| `compute_knn_distance`           | Fix every kNN edge length to `epsilon` (paths count hops); only affects a `KNNGraph` with `edges_are_epsilon=True`. | Compute the distances. |
| `compute_egraph_distance`        | Fix every ε-graph edge length to `epsilon`, which makes `AltEpsilonWeight` zero and the graph empty. | Compute the distances. |
| `condition_is_directional`       | Evaluate a condition once per pair of nodes, as `c(x_i, x_j)` with `i > j`, and keep or remove both directions of the edge. | Evaluate a condition separately for each direction of every edge. |
| `personalised_graph_is_directed` | Treat graphs built with individual conditions as undirected. | Respect `FACE(directed=...)` for graphs built with individual conditions. |
| `include_sink_nodes`             | Only track nodes with at least one outgoing edge. | Reach all nodes, including those with incoming edges only. |
| `reject_negative_weights`        | Run Dijkstra on negative edge weights. | Raise `ValueError` on negative edge weights. |

## Notebooks

Notebooks -- available in `notebooks/` -- are committed without outputs.
The plots they produce are placed in `figures/`.

| Notebook                             | Contents |
|--------------------------------------|----------|
| `01_quickstart`                      | Explaining an instance; presets; configuration switches |
| `02_feasibility_and_personalisation` | Feasibility conditions, per-user constraints |
| `03_step_by_step`                    | The algorithm stage by stage, using the components |
| `04_extending_reface`                | Custom density estimators, transforms and conditions |
| `05_visualisations`                  | FACE visualisations |
| `06_data_exploration`                | Exploration on Adult, German Credit, HELOC, MNIST, two moon and toy data sets |
| `07_gradient_explainer`              | Experimental gradient-based counterfactual search |

To run the notebooks install the `notebook` extra and launch Jupyter Lab:

```sh
uv sync --extra=notebook
uv run jupyter lab
```

## Development

* `uv run ruff check .` to lint the code;
* `uv run ruff format --check .` to check the code format
  (`uv run ruff format .` to format it);
* `uv run nbstripout --verify notebooks/*.ipynb` to verify that the notebooks
  do not have output cells
  (`uv run nbstripout notebooks/*.ipynb` to strip them);
* `uv run pytest` to run code tests
  (tests that need data sets are skipped unless the data are downloaded with
  `uv run python -m reface.data fetch` first);
* `uv run pytest -m slow -n auto` to execute the notebooks; and
* `uv run pre-commit install` to set up a commit hook that strips notebook
  outputs and runs ruff (configured in `.pre-commit-config.yaml`, run on all
  files with `uv run pre-commit run -a`).

## Citation

```bibtex
@inproceedings{poyiadzi2020face,
  title={{FACE}: {Feasible} and actionable counterfactual explanations},
  author={Poyiadzi, Rafael and Sokol, Kacper and Santos-Rodriguez, Raul and
          De Bie, Tijl and Flach, Peter},
  booktitle={Proceedings of the 2020 AAAI/ACM Conference on AI, Ethics, and
             Society},
  publisher={ACM},
  address={New York, NY, USA},
  pages={344--350},
  year={2020},
  doi={10.1145/3375627.3375850}
}
```

[face]: https://doi.org/10.1145/3375627.3375850
[uv]: https://docs.astral.sh/uv/
[mnist]: https://yann.lecun.com/exdb/mnist/
[g-heloc]: https://github.com/5teffen/FICO-xML-Challenge
[w]: https://doi.org/10.2139/ssrn.3063289
