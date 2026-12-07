"""Execute the notebooks (slow, run with ``pytest -m slow``).

Notebooks that need data sets are skipped unless the data are available.
"""

from pathlib import Path

import pytest
from conftest import require_data

ROOT = Path(__file__).resolve().parents[1] / "notebooks"
NEEDS = {
    "paper/fig6_mnist.ipynb": ["mnist_train_images", "mnist_train_labels"],
    "post_paper/2021_mnist.ipynb": ["mnist_train_images", "mnist_train_labels"],
    "post_paper/2019_german_credit_kde.ipynb": ["german_credit"],
    "post_paper/2019_german_credit_knn.ipynb": ["german_credit"],
    "post_paper/2019_adult_egraph.ipynb": ["adult"],
    "post_paper/2019_heloc_knn.ipynb": ["heloc_data"],
}
NOTEBOOKS = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("*/*.ipynb"))


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_runs(notebook):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("torch")
    require_data(*NEEDS.get(notebook, []))
    path = ROOT / notebook
    nb = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
    )
    client.execute()
