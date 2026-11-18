"""The histogram fit (--gmm_fit hist) fits the two contour mixtures to binned features (2026-10-29).

It fits the model of the default fit (GaussianMixture, tol 1e-2 / n_voxels) to binned data, so on a map the two
fits must give the same masks up to a few voxels. The default stays gmm."""
import sys
from pathlib import Path

import mrcfile
import numpy as np
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402
import hist_gmm  # noqa: E402


def _features(n=80000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal([0.1, 0.0], [0.03, 0.01], (3 * n // 4, 2)),
                   rng.normal([0.5, 0.4], [0.1, 0.15], (n // 4, 2))])
    x = np.clip(x, 0, 1)
    x[:, 1] = np.round(x[:, 1] * 255) / 255  # the gradient feature comes from an 8-bit map
    return x


def test_binning_keeps_the_gradient_exact_and_every_voxel():
    x = _features()
    cells, counts = hist_gmm.binned(x, 1024)
    assert counts.sum() == len(x)
    assert set(np.unique(cells[:, 1])) == set(np.unique(x[:, 1]))
    assert len(np.unique(cells[:, 0])) <= 1024


def test_binning_a_single_density_column():
    x = _features()[:, :1]
    cells, counts = hist_gmm.binned(x, 1024)
    assert cells.shape[1] == 1 and counts.sum() == len(x)


def test_unit_weights_give_the_sklearn_maximum_likelihood_fit():
    x = _features()
    sk = GaussianMixture(2, tol=1e-12, max_iter=2000, random_state=0).fit(x)
    ours = hist_gmm.WeightedGMM(2, tol=1e-12).fit(x, np.ones(len(x)))
    o1, o2 = np.argsort(sk.means_[:, 0]), np.argsort(ours.means_[:, 0])
    np.testing.assert_allclose(ours.means_[o2], sk.means_[o1], atol=1e-5)
    np.testing.assert_allclose(ours.covariances_[o2], sk.covariances_[o1], atol=1e-6)


def test_the_binned_fit_labels_voxels_like_the_unbinned_fit():
    x = _features()
    full = hist_gmm.WeightedGMM(2, tol=1e-2 / len(x)).fit(x, np.ones(len(x)))
    hist = hist_gmm.HistogramGMM(2, bins=1024).fit(x)
    a, b = full.predict(x), hist.predict(x)
    if np.argmin(full.means_[:, 0]) != np.argmin(hist.means_[:, 0]):
        b = 1 - b
    assert (a == b).mean() > 0.999


def _ball_map(path, n=96, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.05, (n, n, n)).astype(np.float32)
    z, y, x = np.ogrid[:n, :n, :n]
    c = (n - 1) / 2
    for _ in range(6):
        p = c + rng.uniform(-25, 25, 3)
        r = rng.uniform(6, 11)
        m[(z - p[0]) ** 2 + (y - p[1]) ** 2 + (x - p[2]) ** 2 <= r * r] += 1.0
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(m)
        f.voxel_size = 1.0


def _run(map_path, out, **kw):
    c = contour.gmm_mask(input_map_path=str(map_path), output_folder=str(out), num_components=2, use_grad=True,
                         n_init=3, plot_all=False, morph_radius=3, mask_diameter=95, aggressive=False, **kw)
    with mrcfile.open(Path(out) / "prot_mask.mrc") as f:
        cons = f.data > 0.5  # type: ignore[operator]
    with mrcfile.open(Path(out) / "prot_mask_aggressive.mrc") as f:
        agg = f.data > 0.5  # type: ignore[operator]
    return c, cons, agg


def test_the_histogram_fit_gives_the_gmm_masks_on_a_map(tmp_path):
    _ball_map(tmp_path / "balls.mrc")
    _, cons_vb, agg_vb = _run(tmp_path / "balls.mrc", tmp_path / "vb")
    _, cons_h, agg_h = _run(tmp_path / "balls.mrc", tmp_path / "hist", gmm_fit="hist")
    for a, b in ((cons_vb, cons_h), (agg_vb, agg_h)):
        assert a.sum() > 0
        assert (a != b).sum() <= 0.01 * a.sum()


def test_the_default_fit_is_gmm():
    args = contour.build_parser().parse_args(["-i", "in.mrc", "-o", "out"])
    assert args.gmm_fit == "gmm" and args.hist_bins == 1024
