"""Tests for the CryoREAD refinement-mask binarisation, the --include_nucleic option and the
--piece_rule variant of the density-contour cut."""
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


def _open_close(m, r=3):
    from skimage.morphology import ball, closing, opening
    return closing(opening(m.astype(bool), ball(r)), ball(r))


def test_protein_only_matches_old_rule():
    # option off: protein > cutoff, then opening and closing, exactly as shipped
    p = _probs((16, 16, 16))
    got = contour.build_refinement_mask(p["protein"], 0.3, 3)
    assert np.array_equal(got, _open_close(p["protein"] > 0.3))


def test_nucleic_voxels_are_added_after_the_morphology():
    # a one-voxel-wide strand: the opening would erase it as protein, but as nucleic it stays
    prot = np.zeros((20, 20, 20), np.float32)
    prot[5:15, 5:15, 5:15] = 0.9                       # a block that survives the opening
    strand = np.zeros_like(prot)
    strand[10, 10, 15:19] = 0.9                        # thin line next to it
    nuc = {"sugar": np.zeros_like(prot), "phosphate": strand, "base": np.zeros_like(prot)}
    as_protein = contour.build_refinement_mask(np.maximum(prot, strand), 0.3, 3)
    with_nucleic = contour.build_refinement_mask(prot, 0.3, 3, nuc)
    assert not as_protein[10, 10, 16:19].any()          # the strand is erased beyond the block's rim
    assert with_nucleic[10, 10, 15:19].all()
    assert np.array_equal(with_nucleic & ~(strand > 0.3), contour.build_refinement_mask(prot, 0.3, 3))


def test_nucleic_union_adds_each_class_above_cutoff():
    p = _probs((16, 16, 16))
    nuc = {k: p[k] for k in ("sugar", "phosphate", "base")}
    got = contour.build_refinement_mask(p["protein"], 0.3, 3, nuc)
    want = _open_close(p["protein"] > 0.3) | (p["sugar"] > 0.3) | (p["phosphate"] > 0.3) | (p["base"] > 0.3)
    assert np.array_equal(got, want)


def test_cutoff_is_strict_greater_than():
    prot = np.full((8, 8, 8), 0.3, np.float32)
    base = np.full((8, 8, 8), 0.3, np.float32)
    nuc = {"sugar": np.zeros_like(prot), "phosphate": np.zeros_like(prot), "base": base}
    assert not contour.build_refinement_mask(prot, 0.3, 3, nuc).any()


def test_shape_mismatch_raises():
    prot = np.zeros((4, 4, 4), np.float32)
    nuc = {"sugar": np.zeros((4, 4, 5), np.float32), "phosphate": np.zeros_like(prot),
           "base": np.zeros_like(prot)}
    with pytest.raises(ValueError):
        contour.build_refinement_mask(prot, 0.3, 3, nuc)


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


def test_nucleic_classes_are_included_by_default_and_protein_only_opts_out():
    parse = contour.build_parser().parse_args
    assert parse(["-i", "x.mrc", "-o", "out"]).include_nucleic is True
    assert parse(["-i", "x.mrc", "-o", "out", "--include_nucleic"]).include_nucleic is True   # older command lines
    assert parse(["-i", "x.mrc", "-o", "out", "--protein_only"]).include_nucleic is False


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


def test_resume_does_not_reuse_masks_from_the_first_nucleic_rule(tmp_path):
    old = {"include_nucleic": True, "cutoff_prob": 0.3, "morph_radius": 3}   # first version's record
    contour.write_refinement_settings(str(tmp_path), old)
    assert not contour.refinement_settings_match(str(tmp_path), contour.refinement_settings_for(True, 0.3, 3))
    off = contour.refinement_settings_for(False, 0.3, 3)
    assert off == {"include_nucleic": False, "cutoff_prob": 0.3, "morph_radius": 3}   # option-off record unchanged


# ---- density-contour cut and the piece rule (--piece_rule) ----

def _two_pieces():
    # pre-cut mask with two pieces: A holds one voxel above c = 0.5, B's best voxel equals c
    mask = np.zeros((12, 12, 12), bool)
    mask[1:4, 1:4, 1:4] = True
    mask[7:10, 7:10, 7:10] = True
    seg = np.zeros((12, 12, 12), np.float32)
    seg[2, 2, 2] = 1.0
    seg[8, 8, 8] = 0.5
    return mask, seg


def _random_mask_and_segment(shape=(20, 20, 20)):
    rng = np.random.default_rng(1)
    return rng.uniform(0, 1, shape) > 0.6, rng.uniform(-0.2, 1, shape).astype(np.float32)


def test_density_cut_is_the_shipped_and():
    mask, seg = _random_mask_and_segment()
    assert np.array_equal(contour.apply_density_cut(mask, seg, 0.4), mask & (seg > 0.4))


def test_piece_rule_keeps_whole_pieces_holding_a_voxel_above_c():
    mask, seg = _two_pieces()
    want = np.zeros_like(mask)
    want[1:4, 1:4, 1:4] = True                  # A kept whole, its 26 voxels at or below c included
    assert np.array_equal(contour.apply_piece_rule(mask, seg, 0.5), want)   # B dropped: > c is strict


def test_piece_rule_joins_voxels_touching_at_a_corner():
    mask = np.zeros((6, 6, 6), bool)
    mask[1, 1, 1] = mask[2, 2, 2] = True        # 26-connected, not 6- or 18-connected
    seg = np.zeros((6, 6, 6), np.float32)
    seg[1, 1, 1] = 1.0
    assert contour.apply_piece_rule(mask, seg, 0.5)[2, 2, 2]


def test_piece_rule_lies_between_the_cut_and_the_uncut_mask():
    mask, seg = _random_mask_and_segment()
    piece = contour.apply_piece_rule(mask, seg, 0.4)
    cut = contour.apply_density_cut(mask, seg, 0.4)
    assert not (piece & ~mask).any() and not (cut & ~piece).any()
    assert piece.dtype == bool and cut.dtype == bool


def test_piece_rule_with_a_negative_contour_uses_the_same_comparison():
    # c < 0 (CryoREAD shifted the map): the rule is still input_segment > c, as for the cut
    mask, seg = _two_pieces()
    assert np.array_equal(contour.apply_piece_rule(mask, seg, -0.1), mask)


def test_density_rules_reject_a_segment_on_another_grid():
    with pytest.raises(ValueError):
        contour.apply_density_cut(np.zeros((4, 4, 4), bool), np.zeros((4, 4, 5)), 0.1)
    with pytest.raises(ValueError):
        contour.apply_piece_rule(np.zeros((4, 4, 4), bool), np.zeros((4, 4, 5)), 0.1)


def test_density_cut_variants_off_returns_the_cut_only():
    mask, seg = _two_pieces()
    cut, piece = contour.density_cut_variants(mask, seg, 0.5, piece_rule=False)
    assert np.array_equal(cut, mask & (seg > 0.5)) and piece is None


def test_density_cut_variants_on_returns_both_from_one_mask():
    mask, seg = _two_pieces()
    cut, piece = contour.density_cut_variants(mask, seg, 0.5, piece_rule=True)
    assert piece is not None
    assert np.array_equal(cut, contour.apply_density_cut(mask, seg, 0.5))
    assert np.array_equal(piece, contour.apply_piece_rule(mask, seg, 0.5))


@pytest.mark.parametrize("seg", [None, np.zeros((12, 12, 13), np.float32)])
def test_density_cut_variants_without_a_usable_segment_skip_the_cut(seg):
    # shipped behaviour: no input_segment.mrc, or one on another grid -> warn and keep the uncut
    # mask; the piece rule cannot be applied either, and an uncut mask is not a piece-rule mask
    mask, _ = _two_pieces()
    cut, piece = contour.density_cut_variants(mask, seg, 0.5, piece_rule=True)
    assert np.array_equal(cut, mask) and piece is None


def test_load_input_segment(tmp_path):
    assert contour.load_input_segment(str(tmp_path)) is None
    _write(tmp_path / "input_segment.mrc", np.full((3, 3, 3), 0.25))
    seg = contour.load_input_segment(str(tmp_path))
    assert seg is not None and np.allclose(seg, 0.25)


def test_parser_has_piece_rule_default_off():
    args = contour.build_parser().parse_args(["-i", "x.mrc", "-o", "out"])
    assert args.piece_rule is False
    args = contour.build_parser().parse_args(["-i", "x.mrc", "-o", "out", "--piece_rule"])
    assert args.piece_rule is True


def test_piece_rule_settings_extend_the_primary_record():
    primary = contour.refinement_settings_for(True, 0.3, 3)
    assert "density_rule" not in primary                          # primary record unchanged
    assert contour.piece_rule_settings_for(True, 0.3, 3) == {**primary, "density_rule": "piece_26"}


def test_piece_rule_settings_have_their_own_record(tmp_path):
    primary = contour.refinement_settings_for(False, 0.3, 3)
    piece = contour.piece_rule_settings_for(False, 0.3, 3)
    contour.write_refinement_settings(str(tmp_path), primary)
    assert not contour.refinement_settings_match(str(tmp_path), piece, contour.REFINEMENT_PIECE_SETTINGS_FILE)
    contour.write_refinement_settings(str(tmp_path), piece, contour.REFINEMENT_PIECE_SETTINGS_FILE)
    assert contour.refinement_settings_match(str(tmp_path), primary)
    assert contour.refinement_settings_match(str(tmp_path), piece, contour.REFINEMENT_PIECE_SETTINGS_FILE)


def _fake_chimera(calls):
    def run(cmd, timeout=None):
        calls.append(cmd)
        src, out = cmd[-3], cmd[-1]                 # chimera --nogui script MASK MAP OUT
        with mrcfile.open(src) as m:
            assert m.data is not None
            data = m.data.astype(np.float32) * 0.8  # resampled values in (0, 1)
        with mrcfile.new(out, overwrite=True) as m:
            m.set_data(data)
            m.voxel_size = 1.5
            assert m.header is not None
            m.header.ispg = 0
        return 0
    return run


def test_resample_refinement_mask_resamples_rebinarises_and_records(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(contour, "run_subprocess_realtime", _fake_chimera(calls))
    src, out = tmp_path / "prot_mask_piece.mrc", tmp_path / "prot_mask_piece_resampled.mrc"
    _write(src, np.pad(np.ones((2, 2, 2)), 1))
    settings = contour.piece_rule_settings_for(False, 0.3, 3)
    contour.resample_refinement_mask(str(src), "map.mrc", str(out), settings, contour.REFINEMENT_PIECE_SETTINGS_FILE,
                                     resume=False)
    assert len(calls) == 1 and calls[0][:2] == ["chimera", "--nogui"] and calls[0][-2] == "map.mrc"
    with mrcfile.open(out) as m:
        assert m.data is not None
        assert set(np.unique(m.data)) == {0.0, 1.0} and int(m.data.sum()) == 8
    assert contour.refinement_settings_match(str(tmp_path), settings, contour.REFINEMENT_PIECE_SETTINGS_FILE)
    assert not (tmp_path / contour.REFINEMENT_SETTINGS_FILE).exists()      # primary record untouched


def test_resample_refinement_mask_resume_reuses_only_a_matching_record(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(contour, "run_subprocess_realtime", _fake_chimera(calls))
    src, out = tmp_path / "prot_mask_piece.mrc", tmp_path / "prot_mask_piece_resampled.mrc"
    _write(src, np.pad(np.ones((2, 2, 2)), 1))
    settings = contour.piece_rule_settings_for(False, 0.3, 3)
    for _ in range(2):
        contour.resample_refinement_mask(str(src), "map.mrc", str(out), settings,
                                         contour.REFINEMENT_PIECE_SETTINGS_FILE, resume=True)
    assert len(calls) == 1                                                   # second call reused
    other_cutoff = contour.piece_rule_settings_for(False, 0.5, 3)
    contour.resample_refinement_mask(str(src), "map.mrc", str(out), other_cutoff,
                                     contour.REFINEMENT_PIECE_SETTINGS_FILE, resume=True)
    assert len(calls) == 2                                                   # settings changed


def test_resample_refinement_mask_raises_when_chimera_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(contour, "run_subprocess_realtime", lambda cmd, timeout=None: 3)
    src = tmp_path / "m.mrc"
    _write(src, np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        contour.resample_refinement_mask(str(src), "map.mrc", str(tmp_path / "o.mrc"),
                                         contour.refinement_settings_for(False, 0.3, 3),
                                         contour.REFINEMENT_SETTINGS_FILE, resume=False)


def test_remove_piece_outputs_leaves_the_primary_mask(tmp_path):
    names = [contour.PIECE_MASK_FILE, contour.PIECE_MASK_RESAMPLED_FILE, contour.REFINEMENT_PIECE_SETTINGS_FILE]
    for n in names + ["prot_mask_final.mrc", "prot_mask_final_resampled.mrc", contour.REFINEMENT_SETTINGS_FILE]:
        (tmp_path / n).write_text("x")
    contour.remove_piece_outputs(str(tmp_path))
    assert not any((tmp_path / n).exists() for n in names)
    assert (tmp_path / "prot_mask_final.mrc").exists() and (tmp_path / contour.REFINEMENT_SETTINGS_FILE).exists()
    contour.remove_piece_outputs(str(tmp_path))                             # nothing left: no error


# --- nucleic-off variant (--include_nucleic also writes the mask without the nucleic classes) ---

def _nucleic_case(shape=(20, 20, 20)):
    p = _probs(shape)
    seg = np.random.default_rng(2).uniform(-0.2, 1, shape).astype(np.float32)
    return p, {k: p[k] for k in ("sugar", "phosphate", "base")}, seg


def test_nucleic_off_mask_is_the_protein_only_mask_under_the_same_cut():
    p, nuc, seg = _nucleic_case()
    off, off_piece = contour.nucleic_off_variants(p["protein"], 0.3, 3, seg, 0.4, piece_rule=False)
    assert off_piece is None
    assert np.array_equal(off, contour.apply_density_cut(contour.build_refinement_mask(p["protein"], 0.3, 3), seg, 0.4))
    on, _ = contour.density_cut_variants(contour.build_refinement_mask(p["protein"], 0.3, 3, nuc), seg, 0.4, False)
    assert not np.array_equal(on, off)                         # the nucleic classes change the mask
    assert np.array_equal(on & off, off)                       # and only add voxels


def test_nucleic_off_piece_rule_variant_is_the_piece_rule_on_the_protein_only_mask():
    p, _, seg = _nucleic_case()
    off, off_piece = contour.nucleic_off_variants(p["protein"], 0.3, 3, seg, 0.4, piece_rule=True)
    pre = contour.build_refinement_mask(p["protein"], 0.3, 3)
    assert np.array_equal(off, contour.apply_density_cut(pre, seg, 0.4))
    assert np.array_equal(off_piece, contour.apply_piece_rule(pre, seg, 0.4))


def test_nucleic_off_without_a_usable_segment_mirrors_the_primary_fallback():
    p, _, _ = _nucleic_case()
    off, off_piece = contour.nucleic_off_variants(p["protein"], 0.3, 3, None, 0.4, piece_rule=True)
    assert off_piece is None
    assert np.array_equal(off, contour.build_refinement_mask(p["protein"], 0.3, 3))


def test_nucleic_off_records_are_the_protein_only_records_in_their_own_files(tmp_path):
    assert contour.NONUCLEIC_SETTINGS_FILE not in (
        contour.REFINEMENT_SETTINGS_FILE, contour.REFINEMENT_PIECE_SETTINGS_FILE)
    assert contour.NONUCLEIC_PIECE_SETTINGS_FILE not in (
        contour.REFINEMENT_SETTINGS_FILE, contour.REFINEMENT_PIECE_SETTINGS_FILE, contour.NONUCLEIC_SETTINGS_FILE)
    assert contour.nucleic_off_settings_for(0.3, 3) == contour.refinement_settings_for(False, 0.3, 3)
    assert contour.nucleic_off_settings_for(0.3, 3, piece_rule=True) == contour.piece_rule_settings_for(False, 0.3, 3)


def test_nucleic_off_resume_reuses_a_matching_record_and_rebuilds_a_changed_one(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(contour, "run_subprocess_realtime", _fake_chimera(calls))
    src, out = tmp_path / contour.NONUCLEIC_MASK_FILE, tmp_path / contour.NONUCLEIC_MASK_RESAMPLED_FILE
    _write(src, np.pad(np.ones((2, 2, 2)), 1))
    for cutoff in (0.3, 0.3, 0.5):
        contour.resample_refinement_mask(str(src), "map.mrc", str(out), contour.nucleic_off_settings_for(cutoff, 3),
                                         contour.NONUCLEIC_SETTINGS_FILE, resume=True)
    assert len(calls) == 2                                      # second call reused, third saw a new cutoff
    assert not (tmp_path / contour.REFINEMENT_SETTINGS_FILE).exists()


def test_remove_nucleic_off_outputs_leaves_the_nucleic_on_masks(tmp_path):
    off = [contour.NONUCLEIC_MASK_FILE, contour.NONUCLEIC_MASK_RESAMPLED_FILE, contour.NONUCLEIC_SETTINGS_FILE,
           contour.NONUCLEIC_PIECE_MASK_FILE, contour.NONUCLEIC_PIECE_MASK_RESAMPLED_FILE,
           contour.NONUCLEIC_PIECE_SETTINGS_FILE]
    on = ["prot_mask_final.mrc", "prot_mask_final_resampled.mrc", contour.REFINEMENT_SETTINGS_FILE,
          contour.PIECE_MASK_FILE, contour.PIECE_MASK_RESAMPLED_FILE, contour.REFINEMENT_PIECE_SETTINGS_FILE]
    for n in off + on:
        (tmp_path / n).write_text("x")
    contour.remove_nucleic_off_outputs(str(tmp_path), piece_only=True)
    assert all((tmp_path / n).exists() for n in off[:3] + on)
    assert not any((tmp_path / n).exists() for n in off[3:])
    contour.remove_nucleic_off_outputs(str(tmp_path))
    assert not any((tmp_path / n).exists() for n in off)
    assert all((tmp_path / n).exists() for n in on)
    contour.remove_nucleic_off_outputs(str(tmp_path))          # nothing left: no error
