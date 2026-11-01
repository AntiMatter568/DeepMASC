"""The contour fit is a maximum-likelihood GaussianMixture run to convergence (ticket 59, 2026-11-01): full covariance,
k-means init, seed 0, at most 500 iterations, tol 1e-2 / n_samples (GaussianMixture stops on the per-sample
log-likelihood gain, so this is a gain of 1e-2 summed over all voxels)."""
import sys
from pathlib import Path

import numpy as np
from sklearn import mixture  # type: ignore[import-not-found]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402


def _two_blobs(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal([0.05, 0.0], 0.02, (n, 2))
    protein = rng.normal([0.6, 0.4], 0.1, (n // 4, 2))
    return np.vstack([noise, protein])


def test_fit_is_a_converged_maximum_likelihood_gmm():
    data = _two_blobs()
    g = contour.fit_mixture(data, n_components=2, n_init=3)
    assert type(g) is mixture.GaussianMixture
    assert g.covariance_type == "full" and g.init_params == "kmeans" and g.random_state == 0
    assert g.max_iter == 500 and g.n_init == 3
    assert g.tol == 1e-2 / len(data)
    assert g.converged_


def test_fit_is_deterministic():
    data = _two_blobs()
    a = contour.fit_mixture(data, n_components=2, n_init=3)
    b = contour.fit_mixture(data, n_components=2, n_init=3)
    assert np.array_equal(a.means_, b.means_)
    assert np.array_equal(a.predict(data), b.predict(data))


def test_noise_is_the_low_gradient_blob():
    data = _two_blobs()
    g = contour.fit_mixture(data, n_components=2, n_init=3)
    noise = contour.noise_component(g.means_, use_grad=True)
    assert g.means_[noise, 1] < 0.1
    assert (g.predict(data[:4000]) == noise).mean() > 0.99
