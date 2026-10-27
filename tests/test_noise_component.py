"""The VBGMM noise component is the one with the lowest mean gradient (ticket 55, 2026-10-27).

The shipped rule took the lowest mean density. In three high-res maps (EMD-16281, 46631, 62275) that component held the
map maximum, so the conservative contour equalled the map maximum and every refinement mask came out empty. The
lowest-gradient component is the spike of voxels at gradient 0 (below the 8-bit midrange); on every other map of both
sets the two rules pick the same component. Without the gradient feature the lowest-density rule stays."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402


def test_the_lowest_gradient_component_is_noise_even_when_its_density_is_not_lowest():
    # EMD-46631-like fit: the textured component has the lower mean density
    means = np.array([[0.48, 0.30], [0.52, 0.02]])
    assert contour.noise_component(means, use_grad=True) == 1


def test_the_rules_agree_on_a_typical_map():
    means = np.array([[0.62, 0.41], [0.05, 0.00]])
    assert contour.noise_component(means, use_grad=True) == 1


def test_three_components_take_the_lowest_gradient():
    means = np.array([[0.40, 0.20], [0.10, 0.01], [0.70, 0.50]])
    assert contour.noise_component(means, use_grad=True) == 1


def test_without_the_gradient_feature_the_lowest_density_is_noise():
    means = np.array([[0.62], [0.05]])
    assert contour.noise_component(means, use_grad=False) == 1
    two = np.array([[0.48, 0.30], [0.52, 0.02]])
    assert contour.noise_component(two, use_grad=False) == 0
