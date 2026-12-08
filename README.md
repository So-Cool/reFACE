[![License](https://img.shields.io/github/license/So-Cool/reFACE)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1145/3375627.3375850-blue.svg)][face]

# reFACE

> Reimplementation of FACE
> -- *Feasible and Actionable Counterfactual Explanations* --
> introduced in [this][face] AAAI/ACM AIES research paper.

> [!NOTE]
> From version 0.2 onwards reFACE diverges from *vanilla FACE*:
>
> * the kNN and $\epsilon$-graph edge weights are derived from the same density
>   estimate, $n / (N V_m d^m)$, where $d$ is the edge length:
>   the kNN graph uses $n = k$ for every edge (an approximation, as the ball
>   reaching the $j$-th neighbour holds $j$ data points) and the
>   $\epsilon$-graph uses $n = 1$, so $\epsilon$-graph weights do not depend
>   on $\epsilon$;
> * graphs can be made symmetric (union or mutual edges), with feasibility
>   conditions applied afterwards; and
> * the density threshold can be set relative to the data
>   (`density_quantile`) and a k-NN density estimate can replace the KDE.

FACE explains a prediction by finding data points of the desired class that
can be reached from the explained instance along a *high-density path*
through the data.
It proceeds in three steps:

1. Build a graph over the data:
   a $k$-nearest-neighbour graph, an $\epsilon$-graph or a KDE-weighted graph
   without infeasible edges, e.g., those that decrease age.
   Edges are cheap to traverse in dense regions and expensive in sparse ones.
2. Select candidate counterfactuals:
   points the model confidently assigns to the target class
   (and that lie in dense enough regions).
3. Return the shortest paths from the explained instance to the reachable
   candidates as counterfactual explanations.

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

The optional `notebook` extra installs Jupyter Lab to allow running the
notebooks provided in the [`notebooks/`](notebooks) directory.

## Quick start

Any scikit-learn-style classifier with `predict_proba` can be explained,
e.g., a small neural network:

```py
from sklearn.neural_network import MLPClassifier

from reface import FACE
from reface.data import make_toy_data

X, y = make_toy_data()
model = MLPClassifier((10, 10), max_iter=1000, random_state=0).fit(X, y)

face = FACE(model, "kde", epsilon=0.5, prediction_threshold=0.75).fit(X, y)
best = face.explain(len(X) - 1, target_class=0)[0]
print(best.x, best.distance, best.path)
```

## Package layout

| Module             | Contents |
|--------------------|----------|
| `reface.data`      | Data set catalogue, download and verification; loaders; synthetic data |
| `reface.baselines` | Baseline counterfactual generator |
| `reface.face`      | `FACE` and its building blocks: graph builders (`KNNGraph`, `RadiusGraph`), edge weights, weight transforms, density estimators (`KDEDensity`, `KNNDensity`), shortest paths, feasibility conditions (`Immutable`, `NonDecreasing`, ...); presets |
| `reface.labels`    | Matching class labels with the columns of `predict_proba` |
| `reface.plots`     | Plotting functions |

Additionally, `reface.gradient` holds an *experimental* gradient-based
counterfactual search
(see the [`07_gradient_explainer`](notebooks/07_gradient_explainer.ipynb)
notebook);
it is not part of FACE and its interface may change.

## Data, baselines and FACE configurations

### Data

Data sets are not part of the repository and are downloaded on demand.
Each file is validated against a reference SHA-256 checksum to ensure
reproducibility.
The following commands are available to manage the data sets:

```sh
uv run python -m reface.data status        # show download status and target dir
uv run python -m reface.data fetch adult   # download a data set
uv run python -m reface.data fetch mnist   # download a group of files
uv run python -m reface.data fetch         # download all data sets (not optional files)
```

The following data sets are used by this repo:

| Key                  | File                           | Source | Used by |
|----------------------|--------------------------------|--------|---------|
| `adult`              | `adult.data`                   | UCI                                                | `06_data_exploration` |
| `german`             | `german.data`                  | UCI                                                | `06_data_exploration` |
| `mnist_train_images` | `train-images-idx3-ubyte.gz`   | [MNIST][mnist] mirrors (group `mnist`)             | `05_visualisations`, `06_data_exploration` |
| `mnist_train_labels` | `train-labels-idx1-ubyte.gz`   | [MNIST][mnist] mirrors (group `mnist`)             | `05_visualisations`, `06_data_exploration` |
| `heloc_data`         | `heloc_dataset_v1.csv`         | GitHub [5teffen/FICO-xML-Challenge][g-heloc] (group `heloc`) | `06_data_exploration` |
| `heloc_dictionary`   | `heloc_data_dictionary-2.xlsx` | GitHub, optional (group `heloc`)                   | -- |

They are downloaded into `data/` or `$REFACE_DATA/` if the variable is set.
The Adult and German Credit loaders standardise numerical attributes,
code ordinal attributes as integers and
one-hot encode the other categorical attributes;
the HELOC loader adds an indicator column for every special value
(e.g., "no record") and standardises the features
(`scale=False` keeps the original values).
The MNIST loader scales pixels to $[0, 1]$.

### Baselines

The baseline counterfactual explainer -- implemented in `reface.baselines` --
is based on the method introduced in the
[*Counterfactual explanations without opening the black box: Automated decisions and the GDPR*][w]
paper by Wachter et al. (2017).
It moves the explained instance along the gradient of the model's
target-class probability
(computed exactly for scikit-learn's `MLPClassifier` and with finite
differences for other models),
penalised by its MAD-weighted L1 distance from the starting point;
the penalty is relaxed until the probability reaches the desired threshold.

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
from sklearn.neural_network import MLPClassifier

from reface import FACE
from reface.data import make_toy_data

X, y = make_toy_data()
model = MLPClassifier((10, 10), max_iter=1000, random_state=0).fit(X, y)

face = FACE.from_preset("2019v2", model, "kde", epsilon=0.5).fit(X, y)
best = face.explain(len(X) - 1, target_class=0)[0]
print(best.x, best.distance, best.path)
```

The presets differ in edge weights, neighbourhoods, symmetrisation,
the bandwidth search of the KDE and candidate selection;
`reface.face.presets` lists their settings.

Beyond the presets, `FACE` can be configured with:

* `symmetrise` -- `None` (directed graph), `"union"` (add the reverse of every
  edge) or `"mutual"` (keep only the edges whose reverse exists);
* `edge_conditions` -- feasibility conditions applied to every edge
  (per-query conditions are passed to `FACE.explain` as
  `individual_conditions`);
* `density` -- a density estimator (`KDEDensity` or `KNNDensity`) used by
  density-weighted graphs and to select counterfactuals in dense regions,
  either with an absolute `density_threshold` or with `density_quantile`,
  which requires counterfactuals to be at least as dense as the given
  quantile of the data points;
* `weight_transform` -- the function turning densities into costs
  (`NegLog`, i.e., $-\log$, by default); and
* `clip_negative_weights` -- negative edge weights (densities above 1 under
  $-\log$) raise an error unless they are clipped to this value;
  alternatively, `NegLog(relative=True)` divides densities by their maximum
  so that weights are never negative.

## Notebooks

Notebooks -- available in `notebooks/` -- are committed without outputs.
The plots they produce are placed in `figures/`.

| Notebook                             | Contents |
|--------------------------------------|----------|
| `01_quickstart`                      | Explaining an instance; presets |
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
