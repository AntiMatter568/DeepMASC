"""Tests for the cut options of the refinement mask (--refine_cut, --refine_cut_closing and the
radii of the probability-mask morphology): the old behaviour is reproduced under the matching
settings."""
import sys
from pathlib import Path

import mrcfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402
from test_refinement_mask import _fake_chimera, _write  # noqa: E402


def _smooth(rng, shape, sigma):
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(rng.normal(size=shape), sigma)
    return ((x - x.min()) / (x.max() - x.min())).astype(np.float32)


def _inputs(shape=(32, 32, 32)):
    """Blobby probability and density maps, so the opening keeps something and the cut leaves holes."""
    rng = np.random.default_rng(1)
    return _smooth(rng, shape, 3), _smooth(rng, shape, 1)


def _old_build(prob, cutoff=0.3, r=3):
    from skimage.morphology import ball, closing, opening
    return closing(opening((prob > cutoff).astype(bool), ball(r)).astype(bool), ball(r))


def _old_cut_close(pre, cut, r=3):
    """scripts/postprocess_variants.py cut_close (the analysis cut + closing)."""
    from skimage.morphology import ball, closing
    return closing(np.asarray(cut, bool), ball(r)) & np.asarray(pre, bool)


def test_build_refinement_mask_default_closing_is_the_old_rule():
    prob, _ = _inputs()
    assert np.array_equal(contour.build_refinement_mask(prob, 0.3, 3), _old_build(prob))
    assert np.array_equal(contour.build_refinement_mask(prob, 0.3, 3, closing_radius=3), _old_build(prob))
    assert not np.array_equal(contour.build_refinement_mask(prob, 0.3, 3, closing_radius=1), _old_build(prob))


def test_density_cut_without_closing_is_todays_refinement_mask():
    prob, seg = _inputs()
    pre = contour.build_refinement_mask(prob, 0.3, 3)
    old_cut, old_piece = contour.density_cut_variants(pre, seg, 0.4, piece_rule=True)
    cut, piece = contour.refinement_cut_variants(pre, seg, 0.4, True, "density", None)
    assert np.array_equal(cut, old_cut) and np.array_equal(cut, pre & (seg > 0.4))
    assert np.array_equal(piece, old_piece)


def test_density_cut_with_closing_3_is_the_analysis_cut_closing():
    prob, seg = _inputs()
    pre = contour.build_refinement_mask(prob, 0.3, 3)
    cut, _ = contour.refinement_cut_variants(pre, seg, 0.5, False, "density", 3)
    assert np.array_equal(cut, _old_cut_close(pre, pre & (seg > 0.5)))
    assert not np.array_equal(cut, pre & (seg > 0.5))


def test_conservative_and_none_keep_the_uncut_mask_on_the_cryoread_grid():
    prob, seg = _inputs()
    pre = contour.build_refinement_mask(prob, 0.3, 3)
    for cut in ("conservative", "none"):
        got, piece = contour.refinement_cut_variants(pre, seg, 0.4, False, cut, None)
        assert np.array_equal(got, pre) and piece is None
        _, piece = contour.refinement_cut_variants(pre, seg, 0.4, True, cut, None)
        assert np.array_equal(piece, contour.apply_piece_rule(pre, seg, 0.4))   # piece rule whatever the cut


def test_map_grid_step_conservative_cut_and_closing(tmp_path):
    rng = np.random.default_rng(2)
    uncut = rng.uniform(0, 1, (20, 20, 20)) > 0.3
    cons = rng.uniform(0, 1, (20, 20, 20)) > 0.5
    _write(tmp_path / contour.CONSERVATIVE_MASK_FILE, cons.astype(np.float32))
    assert contour.map_grid_cut_step(str(tmp_path), "density", None) is None
    assert contour.map_grid_cut_step(str(tmp_path), "none", None) is None
    plain = contour.map_grid_cut_step(str(tmp_path), "conservative", None)(uncut)
    assert np.array_equal(plain, uncut & cons)
    closed = contour.map_grid_cut_step(str(tmp_path), "conservative", 3)(uncut)
    assert np.array_equal(closed, _old_cut_close(uncut, uncut & cons))       # ticket 62 construction


def test_resample_applies_the_map_grid_step_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(contour, "run_subprocess_realtime", _fake_chimera(calls))
    src, out = tmp_path / "prot_mask_final.mrc", tmp_path / "prot_mask_final_resampled.mrc"
    _write(src, np.pad(np.ones((4, 4, 4)), 2))
    cons = np.zeros((8, 8, 8), np.float32)
    cons[:, :, :4] = 1
    _write(tmp_path / contour.CONSERVATIVE_MASK_FILE, cons)
    settings = contour.refinement_settings_for(True, 0.3, 3, cut="conservative")
    step = contour.map_grid_cut_step(str(tmp_path), "conservative", None)
    for _ in range(2):
        contour.resample_refinement_mask(str(src), "map.mrc", str(out), settings,
                                         contour.REFINEMENT_SETTINGS_FILE, resume=True, map_grid_step=step)
    assert len(calls) == 1
    with mrcfile.open(out) as m:
        assert int(m.data.sum()) == 32 and np.isclose(m.voxel_size.z, 1.5)


def test_settings_record_of_the_old_construction_is_unchanged():
    old = {"include_nucleic": True, "cutoff_prob": 0.3, "morph_radius": 3, "nucleic_rule": "added_after_morphology"}
    assert contour.refinement_settings_for(True, 0.3, 3) == old
    assert contour.refinement_settings_for(True, 0.3, 3, 3, "density", None) == old
    assert contour.refinement_settings_for(True, 0.3, 3, cut="conservative") == {**old, "cut": "conservative"}
    assert contour.refinement_settings_for(True, 0.3, 3, cut_closing_radius=3) == {**old, "cut_closing_radius": 3}
    assert contour.refinement_settings_for(True, 0.3, 3, closing_radius=2) == {**old, "closing_radius": 2}
    assert contour.nucleic_off_settings_for(0.3, 3, cut="conservative") == \
        contour.refinement_settings_for(False, 0.3, 3, cut="conservative")


def test_closing_radius_in_angstrom():
    vs = np.rec.array((1.0, 1.0, 1.0), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    assert contour.closing_radius_voxels(3, None, vs) == 3
    assert contour.closing_radius_voxels(3, 4.2, vs) == 4
    vs = np.rec.array((0.83, 0.83, 0.83), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    assert contour.closing_radius_voxels(3, 2.5, vs) == 3


def test_conservative_cut_needs_one_grid():
    import pytest
    with pytest.raises(ValueError):
        contour.conservative_cut(np.ones((4, 4, 4)), np.ones((4, 4, 5)))
    assert contour.conservative_cut(np.full((2, 2, 2), 0.6), np.full((2, 2, 2), 0.4)).sum() == 0
