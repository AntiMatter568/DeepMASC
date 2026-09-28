"""Tests for the CryoREAD refinement-mask binarisation and the --include_nucleic option."""
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402


def _probs(shape=(8, 8, 8)):
    rng = np.random.default_rng(0)
    return {k: rng.uniform(0, 1, shape).astype(np.float32)
            for k in ("protein", "sugar", "phosphate", "base")}


def test_protein_only_matches_old_rule():
    p = _probs()
    got = contour.binarize_refinement_probs(p["protein"], 0.3)
    assert np.array_equal(got, p["protein"] > 0.3)


def test_nucleic_union_adds_each_class_above_cutoff():
    p = _probs()
    nuc = {k: p[k] for k in ("sugar", "phosphate", "base")}
    got = contour.binarize_refinement_probs(p["protein"], 0.3, nuc)
    want = (p["protein"] > 0.3) | (p["sugar"] > 0.3) | (p["phosphate"] > 0.3) | (p["base"] > 0.3)
    assert np.array_equal(got, want)


def test_nucleic_voxel_without_protein_is_kept():
    prot = np.zeros((4, 4, 4), np.float32)
    sugar = np.zeros_like(prot)
    sugar[1, 2, 3] = 0.9
    nuc = {"sugar": sugar, "phosphate": np.zeros_like(prot), "base": np.zeros_like(prot)}
    got = contour.binarize_refinement_probs(prot, 0.3, nuc)
    assert got.sum() == 1 and got[1, 2, 3]


def test_cutoff_is_strict_greater_than():
    prot = np.full((2, 2, 2), 0.3, np.float32)
    base = np.full((2, 2, 2), 0.3, np.float32)
    nuc = {"sugar": np.zeros_like(prot), "phosphate": np.zeros_like(prot), "base": base}
    assert not contour.binarize_refinement_probs(prot, 0.3, nuc).any()


def test_shape_mismatch_raises():
    prot = np.zeros((4, 4, 4), np.float32)
    nuc = {"sugar": np.zeros((4, 4, 5), np.float32), "phosphate": np.zeros_like(prot),
           "base": np.zeros_like(prot)}
    with pytest.raises(ValueError):
        contour.binarize_refinement_probs(prot, 0.3, nuc)


def _write(path, arr):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(arr.astype(np.float32))


def test_load_nucleic_probs_prefers_stage_dir_then_top_level(tmp_path):
    stage = tmp_path / "2nd_stage_detection"
    stage.mkdir()
    a = np.ones((3, 3, 3), np.float32)
    _write(stage / "chain_sugar_prob.mrc", a * 0.1)
    _write(tmp_path / "chain_sugar_prob.mrc", a * 0.9)          # stale top-level copy is ignored
    _write(tmp_path / "chain_phosphate_prob.mrc", a * 0.2)      # only preserved copy exists
    _write(stage / "chain_base_prob.mrc", a * 0.3)
    got = contour.load_nucleic_probs(str(tmp_path))
    assert set(got) == {"sugar", "phosphate", "base"}
    assert np.allclose(got["sugar"], 0.1) and np.allclose(got["phosphate"], 0.2)


def test_load_nucleic_probs_missing_class_raises(tmp_path):
    (tmp_path / "2nd_stage_detection").mkdir()
    _write(tmp_path / "2nd_stage_detection" / "chain_sugar_prob.mrc", np.zeros((2, 2, 2)))
    with pytest.raises(FileNotFoundError):
        contour.load_nucleic_probs(str(tmp_path))


def test_parser_has_include_nucleic_default_off():
    args = contour.build_parser().parse_args(["-i", "x.mrc", "-o", "out"])
    assert args.include_nucleic is False
    args = contour.build_parser().parse_args(["-i", "x.mrc", "-o", "out", "--include_nucleic"])
    assert args.include_nucleic is True


def test_find_cryoread_prob_stage_first_then_top_level(tmp_path):
    (tmp_path / "2nd_stage_detection").mkdir()
    assert contour.find_cryoread_prob(str(tmp_path), "protein") is None
    _write(tmp_path / "chain_protein_prob.mrc", np.zeros((2, 2, 2)))
    assert contour.find_cryoread_prob(str(tmp_path), "protein").endswith("/chain_protein_prob.mrc")
    _write(tmp_path / "2nd_stage_detection" / "chain_protein_prob.mrc", np.zeros((2, 2, 2)))
    assert "2nd_stage_detection" in contour.find_cryoread_prob(str(tmp_path), "protein")


def test_nucleic_probs_available(tmp_path):
    assert not contour.nucleic_probs_available(str(tmp_path))
    for cls in ("sugar", "phosphate"):
        _write(tmp_path / f"chain_{cls}_prob.mrc", np.zeros((2, 2, 2)))
    assert not contour.nucleic_probs_available(str(tmp_path))
    _write(tmp_path / "chain_base_prob.mrc", np.zeros((2, 2, 2)))
    assert contour.nucleic_probs_available(str(tmp_path))


def test_refinement_settings_record_round_trip(tmp_path):
    s = {"include_nucleic": True, "cutoff_prob": 0.3, "morph_radius": 3}
    assert not contour.refinement_settings_match(str(tmp_path), s)      # no record yet
    contour.write_refinement_settings(str(tmp_path), s)
    assert contour.refinement_settings_match(str(tmp_path), s)
    assert not contour.refinement_settings_match(str(tmp_path), {**s, "include_nucleic": False})
    assert not contour.refinement_settings_match(str(tmp_path), {**s, "cutoff_prob": 0.5})


def test_cleanup_refreshes_stale_top_level_class_maps(tmp_path):
    stage = tmp_path / "2nd_stage_detection"
    stage.mkdir()
    for cls in ("protein", "sugar", "phosphate", "base"):
        _write(stage / f"chain_{cls}_prob.mrc", np.full((2, 2, 2), 0.7))
    _write(tmp_path / "chain_sugar_prob.mrc", np.full((2, 2, 2), 0.1))   # stale copy from an old run
    contour._cleanup_cryoread_intermediates(str(tmp_path), keep_nucleic_classes=True)
    assert not stage.exists()
    got = contour.load_nucleic_probs(str(tmp_path))
    assert all(np.allclose(v, 0.7) for v in got.values())


def test_rebinarize_keeps_volume_header(tmp_path):
    # Chimera writes the resampled mask with ispg 0; re-binarising it with mrcfile in r+ mode
    # used to reset mz to 1, which made the z voxel size equal the whole cell (e.g. 179 A).
    f = tmp_path / "resampled.mrc"
    with mrcfile.new(f) as m:
        m.set_data(np.linspace(0, 1, 512, dtype=np.float32).reshape(8, 8, 8))
        m.voxel_size = 1.245
        m.header.ispg = 0
    contour.rebinarize_mask_file(str(f), 0.5)
    with mrcfile.open(f) as m:
        assert (int(m.header.mx), int(m.header.my), int(m.header.mz)) == (8, 8, 8)
        assert np.allclose([m.voxel_size.x, m.voxel_size.y, m.voxel_size.z], 1.245)
        assert set(np.unique(m.data)) <= {0.0, 1.0}
        assert int((m.data > 0).sum()) == int((np.linspace(0, 1, 512) > 0.5).sum())
