from pathlib import Path

import mrcfile
import numpy as np
from sklearn import mixture  # type: ignore[import-not-found]
import os
import subprocess
import time

from skimage.morphology import ball, opening, closing  # type: ignore[import-not-found]
from skimage.filters import rank  # type: ignore[import-not-found]
from skimage.util import img_as_ubyte  # type: ignore[import-not-found]
from scipy.ndimage import label, zoom

import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")
from loguru import logger  # type: ignore[import-not-found]
from utils import run_subprocess_realtime
import hist_gmm
import shutil
import sys

# change to relative path to this file
CURR_SCIPT_PATH = Path(__file__).absolute().parent
CRYOREAD_PATH = CURR_SCIPT_PATH / "CryoREAD"


def create_spherical_mask(array_shape, radius=95):
    if len(array_shape) != 3:
        raise ValueError("Array must be 3D")

    min_dim = min(array_shape)
    radius = (min_dim * radius / 100) / 2

    z, y, x = np.ogrid[: array_shape[0], : array_shape[1], : array_shape[2]]
    center_z, center_y, center_x = (
        array_shape[0] / 2,
        array_shape[1] / 2,
        array_shape[2] / 2,
    )

    dist_from_center = np.sqrt(
        (x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2
    )

    return dist_from_center <= radius


def run_cryoREAD(
    mrc_path, output_folder, batch_size=8, gpu_id=None, contour_level=0.0, debug=False
):
    output_folder = str(Path(output_folder).absolute())

    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    logger.info(f"Using output directory: {output_folder}")

    try:
        # Use absolute path to main.py in CryoREAD directory
        cryoread_main_path = CRYOREAD_PATH / "main.py"

        # Prepare the command for running CryoREAD
        cmd = [
            sys.executable,
            str(cryoread_main_path),
            "--mode=0",
            f"-F={mrc_path}",
            f"--contour={contour_level}",
            f"--gpu={gpu_id}",
            f"--batch_size={batch_size}",
            f"--prediction_only",
            f"--resolution=2.0",
            f"--output={output_folder}",
        ]

        logger.info("Running CryoREAD command: " + " ".join(cmd))

        # Run the command with CryoREAD directory as working directory
        exit_code = run_subprocess_realtime(cmd)  # No timeout for CryoREAD

        if exit_code != 0:
            logger.error(f"CryoREAD process exited with code {exit_code}")
            return False

        logger.info("CryoREAD completed successfully")
        return True  # Return success status

    except Exception as e:
        logger.error(f"Error running CryoREAD: {str(e)}")
        return False


# CryoREAD classes added to the refinement mask (default; --protein_only leaves them out). Each is an independent
# sigmoid probability; the base-type classes (A, UT, C, G) are subsumed by "base".
NUCLEIC_CLASSES = ("sugar", "phosphate", "base")


def build_refinement_mask(protein_prob, cutoff, morph_radius, nucleic_probs=None, closing_radius=None):
    """Refinement mask before the density-contour cut.

    Voxels whose protein probability exceeds `cutoff`, cleaned by an opening with
    ball(morph_radius) then a closing with ball(closing_radius) (default: morph_radius, the
    shipped behaviour). With `nucleic_probs` ({class: array}),
    voxels where any nucleic class exceeds `cutoff` are added after the morphology: an opening
    removes anything narrower than the ball, which includes the sugar-phosphate backbone, so the
    nucleic classes are not passed through it."""
    for name, prob in (nucleic_probs or {}).items():
        if prob.shape != protein_prob.shape:
            raise ValueError(f"{name} probability grid {prob.shape} != protein grid {protein_prob.shape}")
    if closing_radius is None:
        closing_radius = morph_radius
    mask = opening((protein_prob > cutoff).astype(bool), ball(morph_radius))
    mask = closing(mask.astype(bool), ball(closing_radius))
    for prob in (nucleic_probs or {}).values():
        mask = mask | (prob > cutoff)
    return mask


# Connectivity of the piece rule (--piece_rule): 26 (faces, edges and corners).
PIECE_RULE_STRUCTURE = np.ones((3, 3, 3), bool)

# Outputs of the piece-rule variant, written beside prot_mask_final*.mrc.
PIECE_MASK_FILE = "prot_mask_piece.mrc"
PIECE_MASK_RESAMPLED_FILE = "prot_mask_piece_resampled.mrc"

# Outputs of the nucleic-off variants: unless --protein_only, the refinement mask the same run
# gives without the nucleic classes (cut at c, and the piece-rule variant with --piece_rule).
NONUCLEIC_MASK_FILE = "prot_mask_nonucleic.mrc"
NONUCLEIC_MASK_RESAMPLED_FILE = "prot_mask_nonucleic_resampled.mrc"
NONUCLEIC_PIECE_MASK_FILE = "prot_mask_piece_nonucleic.mrc"
NONUCLEIC_PIECE_MASK_RESAMPLED_FILE = "prot_mask_piece_nonucleic_resampled.mrc"


def _check_segment_grid(mask, segment):
    if segment.shape != mask.shape:
        raise ValueError(f"input_segment grid {segment.shape} != mask grid {mask.shape}")


def apply_density_cut(mask, segment, contour):
    """The shipped density-contour cut: keep the mask voxels whose input_segment value exceeds
    `contour` (the conservative GMM contour CryoREAD ran with)."""
    _check_segment_grid(mask, segment)
    return np.asarray(mask, bool) & (segment > contour)


def apply_piece_rule(mask, segment, contour):
    """Piece rule (--piece_rule): keep, whole, every 26-connected piece of `mask` that holds at
    least one voxel whose input_segment value exceeds `contour`, and drop the other pieces.
    Unlike the cut, a kept piece keeps its voxels at or below the contour."""
    _check_segment_grid(mask, segment)
    mask = np.asarray(mask, bool)
    labels, _ = label(mask, structure=PIECE_RULE_STRUCTURE)  # type: ignore[misc]
    keep = np.unique(labels[mask & (segment > contour)])
    return np.isin(labels, keep[keep > 0])


# The cut of the refinement mask (--refine_cut): "conservative" keeps the voxels of the uncut
# mask, resampled to the input map grid, that lie inside the conservative mask prot_mask.mrc;
# "density" keeps the voxels whose input_segment value exceeds the contour, on the CryoREAD grid
# (the shipped cut); "none" keeps the uncut mask.
REFINE_CUTS = ("conservative", "density", "none")
CONSERVATIVE_MASK_FILE = "prot_mask.mrc"


def cut_closing(uncut, cut, radius):
    """The cut closed with ball(radius), kept inside the uncut mask: closing(cut) & uncut."""
    return closing(np.asarray(cut, bool), ball(radius)) & np.asarray(uncut, bool)


def conservative_cut(uncut, conservative):
    """The uncut refinement mask AND the conservative mask (both on the input map grid, > 0.5)."""
    uncut, conservative = np.asarray(uncut), np.asarray(conservative)
    if uncut.shape != conservative.shape:
        raise ValueError(f"conservative mask grid {conservative.shape} != refinement mask grid {uncut.shape}")
    return (uncut > 0.5) & (conservative > 0.5)


def load_conservative_mask(output_folder):
    with mrcfile.open(os.path.join(output_folder, CONSERVATIVE_MASK_FILE), permissive=True) as mrc:
        return mrc.data.copy()  # type: ignore[union-attr]


def closing_radius_voxels(radius_vox, radius_a, voxel_size):
    """The closing radius in voxels: `radius_a` (A) divided by the mean voxel size of the grid
    the closing runs on and rounded, when given; else `radius_vox`."""
    if radius_a is None:
        return int(radius_vox)
    vox = float(np.mean([voxel_size.x, voxel_size.y, voxel_size.z]))
    return int(round(radius_a / vox))


def map_grid_cut_step(output_folder, cut, closing_radius):
    """The steps of the refinement-mask construction that run on the input map grid, as a
    function of the resampled uncut mask (binary), or None when there are none: the
    conservative cut, then the closing (closing_radius in input-map voxels, or None for none)."""
    if cut != "conservative":
        return None

    def step(uncut):
        mask = conservative_cut(uncut, load_conservative_mask(output_folder))
        if closing_radius is not None:
            mask = cut_closing(uncut > 0.5, mask, closing_radius)
        return mask

    return step


def refinement_cut_variants(mask, segment, contour, piece_rule, cut="density", cut_closing_radius=None):
    """(mask on the CryoREAD grid, piece-rule mask or None), both from the same uncut mask.

    With the density cut: the cut at `contour` (density_cut_variants), then, with
    `cut_closing_radius` (CryoREAD-grid voxels), cut_closing. With the conservative cut and with
    none: the uncut mask (the conservative cut and its closing follow on the input map grid,
    map_grid_cut_step). The piece-rule mask is made from the uncut mask whatever the cut."""
    mask = np.asarray(mask, bool)
    if cut != "density" and not piece_rule:
        return mask, None
    cut_mask, piece = density_cut_variants(mask, segment, contour, piece_rule)
    if cut != "density":
        return mask, piece
    if cut_closing_radius is not None:
        cut_mask = cut_closing(mask, cut_mask, cut_closing_radius)
    return cut_mask, piece


def load_input_segment(output_folder):
    """CryoREAD's input_segment.mrc (the map it segmented), or None if absent."""
    path = os.path.join(output_folder, "input_segment.mrc")
    if not os.path.exists(path):
        return None
    with mrcfile.open(path, permissive=True) as mrc:
        return mrc.data.copy()  # type: ignore[union-attr]


def density_cut_variants(mask, segment, contour, piece_rule):
    """(cut mask, piece-rule mask or None), both from the same pre-cut mask. Without a usable
    segment (missing, or on another grid) the cut is skipped with a warning, as shipped, and no
    piece-rule mask is made: an uncut mask is not a piece-rule mask."""
    if segment is None:
        logger.warning("input_segment.mrc not found; skipping density-contour fix")
    elif segment.shape != mask.shape:
        logger.warning(
            f"input_segment grid {segment.shape} != mask grid {mask.shape}; skipping density-contour fix"
        )
    else:
        piece = apply_piece_rule(mask, segment, contour) if piece_rule else None
        return apply_density_cut(mask, segment, contour), piece
    if piece_rule:
        logger.warning("piece-rule variant not written: no usable input_segment.mrc")
    return mask, None


def nucleic_off_variants(protein_prob, cutoff, morph_radius, segment, contour, piece_rule,
                         closing_radius=None, cut="density", cut_closing_radius=None):
    """(cut mask, piece-rule mask or None) of the refinement mask without the nucleic classes:
    the protein-only mask put through the same rules as the nucleic-on mask
    (refinement_cut_variants; the map-grid steps of the conservative cut follow after the resample)."""
    mask = build_refinement_mask(protein_prob, cutoff, morph_radius, closing_radius=closing_radius)
    return refinement_cut_variants(mask, segment, contour, piece_rule, cut, cut_closing_radius)


def rebinarize_mask_file(path, threshold=0.5):
    """Binarise an MRC mask in place (value > threshold -> 1) and keep it a 3D volume.

    Chimera writes the resampled mask with ispg 0 (image stack); mrcfile's set_data on such a
    file resets mz to 1, so the z voxel size became the whole cell. Mark it a volume and restore
    the voxel size read before rewriting."""
    with mrcfile.open(path, mode="r+") as mrc:
        voxel = mrc.voxel_size.copy()
        mrc.header.ispg = 1  # type: ignore[union-attr]
        mrc.set_data((mrc.data > threshold).astype(np.float32))  # type: ignore[union-attr]
        mrc.voxel_size = voxel


def find_cryoread_prob(output_folder, cls):
    """Path of CryoREAD's `cls` probability map: 2nd_stage_detection/ (fresh run) first,
    then the top-level copy preserved by _cleanup_cryoread_intermediates; None if absent."""
    name = f"chain_{cls}_prob.mrc"
    for cand in (
        os.path.join(output_folder, "2nd_stage_detection", name),
        os.path.join(output_folder, name),
    ):
        if os.path.exists(cand):
            return cand
    return None


def nucleic_probs_available(output_folder):
    """True when every class in NUCLEIC_CLASSES has a probability map to load."""
    return all(find_cryoread_prob(output_folder, cls) for cls in NUCLEIC_CLASSES)


def load_nucleic_probs(output_folder):
    """Load CryoREAD's sugar, phosphate and base probability maps (see find_cryoread_prob).
    Raises FileNotFoundError if a class is missing."""
    out = {}
    for cls in NUCLEIC_CLASSES:
        path = find_cryoread_prob(output_folder, cls)
        if path is None:
            raise FileNotFoundError(f"CryoREAD {cls} probability map not found in {output_folder}")
        with mrcfile.open(path, permissive=True) as m:
            out[cls] = m.data.copy()  # type: ignore[union-attr]
        logger.info(f"Loaded {cls} probability map from {path}")
    return out


# Settings that change prot_mask_final.mrc. Recorded next to the resampled mask so a
# --resume run with different settings resamples again instead of reusing a stale mask.
REFINEMENT_SETTINGS_FILE = "refinement_mask_settings.json"


def write_refinement_settings(output_folder, settings, settings_file=REFINEMENT_SETTINGS_FILE):
    import json

    with open(os.path.join(output_folder, settings_file), "w") as fh:
        json.dump(settings, fh, sort_keys=True)


def refinement_settings_for(include_nucleic, cutoff_prob, morph_radius, closing_radius=None,
                            cut="density", cut_closing_radius=None):
    """Settings recorded next to a resampled refinement mask, so --resume reuses it only when
    they match. With nucleic classes the rule is recorded too: masks made by the first version
    of the option (nucleic classes passed through the morphology) must not be reused.
    `morph_radius` and `closing_radius` are the opening and closing radii of the probability
    mask, `cut` and `cut_closing_radius` the cut (REFINE_CUTS) and the closing after it (None:
    none). The density cut without a closing and with equal radii gives the shipped record."""
    settings = {
        "include_nucleic": bool(include_nucleic),
        "cutoff_prob": float(cutoff_prob),
        "morph_radius": int(morph_radius),
    }
    if closing_radius is not None and int(closing_radius) != int(morph_radius):
        settings["closing_radius"] = int(closing_radius)
    if include_nucleic:
        settings["nucleic_rule"] = "added_after_morphology"
    if cut != "density":
        settings["cut"] = cut
    if cut_closing_radius is not None:
        settings["cut_closing_radius"] = int(cut_closing_radius)
    return settings


# Record for the piece-rule variant (--piece_rule), kept apart from the primary record so the
# option does not change what --resume decides about prot_mask_final_resampled.mrc.
REFINEMENT_PIECE_SETTINGS_FILE = "refinement_mask_piece_settings.json"


def piece_rule_settings_for(include_nucleic, cutoff_prob, morph_radius, closing_radius=None):
    """Settings recorded next to the resampled piece-rule mask: the record of the uncut mask
    (density cut, no closing after it) plus the rule."""
    return {**refinement_settings_for(include_nucleic, cutoff_prob, morph_radius, closing_radius),
            "density_rule": "piece_26"}


# Records for the nucleic-off variants (--include_nucleic), apart from the nucleic-on records.
NONUCLEIC_SETTINGS_FILE = "refinement_mask_nonucleic_settings.json"
NONUCLEIC_PIECE_SETTINGS_FILE = "refinement_mask_nonucleic_piece_settings.json"


def nucleic_off_settings_for(cutoff_prob, morph_radius, piece_rule=False, closing_radius=None,
                             cut="density", cut_closing_radius=None):
    """Settings recorded next to a resampled nucleic-off mask: those of the same mask made by a
    run without --include_nucleic."""
    if piece_rule:
        return piece_rule_settings_for(False, cutoff_prob, morph_radius, closing_radius)
    return refinement_settings_for(False, cutoff_prob, morph_radius, closing_radius, cut, cut_closing_radius)


def refinement_settings_match(output_folder, settings, settings_file=REFINEMENT_SETTINGS_FILE):
    import json

    path = os.path.join(output_folder, settings_file)
    if not os.path.exists(path):
        return False
    with open(path) as fh:
        return json.load(fh) == settings


def remove_piece_outputs(output_folder):
    """Delete the piece-rule outputs and their record, so a run that makes no piece-rule mask
    does not leave one from an earlier run next to its primary mask."""
    for name in (PIECE_MASK_FILE, PIECE_MASK_RESAMPLED_FILE, REFINEMENT_PIECE_SETTINGS_FILE):
        path = os.path.join(output_folder, name)
        if os.path.lexists(path):
            os.remove(path)
            logger.info(f"Removed piece-rule output from an earlier run: {path}")


def remove_nucleic_off_outputs(output_folder, piece_only=False):
    """Delete the nucleic-off outputs and their records (only the piece-rule ones with
    piece_only), so a run that makes no such mask does not leave one from an earlier run."""
    names = [NONUCLEIC_PIECE_MASK_FILE, NONUCLEIC_PIECE_MASK_RESAMPLED_FILE, NONUCLEIC_PIECE_SETTINGS_FILE]
    if not piece_only:
        names += [NONUCLEIC_MASK_FILE, NONUCLEIC_MASK_RESAMPLED_FILE, NONUCLEIC_SETTINGS_FILE]
    for name in names:
        path = os.path.join(output_folder, name)
        if os.path.lexists(path):
            os.remove(path)
            logger.info(f"Removed nucleic-off output from an earlier run: {path}")


def resample_refinement_mask(mask_path, input_map_path, resampled_path, settings, settings_file, resume,
                             map_grid_step=None):
    """Resample a refinement mask onto the input map's grid with Chimera, re-binarise it at 0.5,
    apply `map_grid_step` (a function of the binary resampled mask, e.g. the conservative cut)
    if given, and record the settings it was made with in `settings_file` (next to `resampled_path`).
    With `resume`, an existing resampled file (not a symlink) whose record matches `settings`
    is reused instead of resampled again."""
    output_folder = os.path.dirname(os.path.abspath(resampled_path))
    if (
        resume
        and os.path.exists(resampled_path)
        and not os.path.islink(resampled_path)
        and refinement_settings_match(output_folder, settings, settings_file)
    ):
        logger.info(f"Resuming: skipping Chimera resampling, using existing {resampled_path}")
        reused = True
    else:
        reused = False
        resample_script_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "resample_chimera.py"
        )
        cmd = [
            "chimera",
            "--nogui",
            resample_script_path,
            mask_path,
            input_map_path,
            resampled_path,
        ]
        logger.info(f"Running chimera resampling command: {' '.join(cmd)}")
        try:
            exit_code = run_subprocess_realtime(
                cmd, timeout=1200
            )  # 20 minutes timeout for Chimera (large maps resample slowly)
        except subprocess.TimeoutExpired:
            logger.error("Chimera resampling timed out after 1200 seconds")
            raise ValueError("# Logical Error: Chimera resampling timed out")

        if exit_code != 0:
            logger.error(f"Chimera failed with exit code {exit_code}")
            raise ValueError(
                f"# Logical Error: Chimera failed with exit code {exit_code}"
            )
        else:
            logger.info("Resampling completed successfully")

    rebinarize_mask_file(resampled_path, 0.5)
    logger.info("Re-binarized resampled mask at threshold 0.5")
    if map_grid_step is not None and not reused:
        with mrcfile.open(resampled_path, mode="r+") as mrc:
            voxel = mrc.voxel_size.copy()
            mrc.set_data(np.asarray(map_grid_step(mrc.data > 0.5)).astype(np.float32))  # type: ignore[union-attr]
            mrc.voxel_size = voxel
        logger.info("Applied the input-map-grid steps of the refinement-mask construction")
    write_refinement_settings(output_folder, settings, settings_file)


def _cleanup_cryoread_intermediates(output_folder, keep_nucleic_classes=False):
    """Remove CryoREAD intermediate prediction directories after refinement mask generation.

    The per-voxel protein-probability map (2nd_stage_detection/chain_protein_prob.mrc) is
    preserved by copying it to the top-level output folder before cleanup, so the refinement
    mask can be re-thresholded at a different cutoff_prob later without re-running CryoREAD.
    With keep_nucleic_classes (--include_nucleic) the sugar, phosphate and base maps are kept
    the same way. Copies from this run replace any older top-level copies.
    """
    cleaned_size = 0

    # Preserve the per-class probability maps (small) before deleting the bulky
    # intermediates, so the refinement mask can be re-thresholded later without
    # re-running CryoREAD. Keep the protein channel and a nucleic-acid aggregate
    # (sum of the 7 non-protein CryoREAD classes) so complex-aware (protein+nucleic)
    # masks can also be built later.
    stage = os.path.join(output_folder, "2nd_stage_detection")
    prob_src = os.path.join(stage, "chain_protein_prob.mrc")
    prob_dst = os.path.join(output_folder, "chain_protein_prob.mrc")
    if os.path.exists(prob_src):
        shutil.copy2(prob_src, prob_dst)
        logger.info(f"Preserved protein-probability map -> {prob_dst}")

    nuc_classes = ["sugar", "phosphate", "A", "UT", "C", "G", "base"]
    nuc_dst = os.path.join(output_folder, "chain_nucleic_prob.mrc")
    if os.path.exists(prob_src) and not os.path.exists(nuc_dst):
        try:
            nuc_sum = None
            ref_voxel = ref_origin = ref_cella = None
            for cls in nuc_classes:
                p = os.path.join(stage, f"chain_{cls}_prob.mrc")
                if not os.path.exists(p):
                    continue
                with mrcfile.open(p, permissive=True) as m:
                    arr = m.data.astype("float32").copy()  # type: ignore[union-attr]
                    if ref_voxel is None:
                        ref_voxel = float(m.voxel_size.x)
                        ref_origin = tuple(float(x) for x in (m.header.origin.x, m.header.origin.y, m.header.origin.z))
                        ref_cella = (float(m.header.cella.x), float(m.header.cella.y), float(m.header.cella.z))
                nuc_sum = arr if nuc_sum is None else nuc_sum + arr
            if nuc_sum is not None:
                import numpy as _np
                nuc_sum = _np.clip(nuc_sum, 0.0, 1.0).astype("float32")
                with mrcfile.new(nuc_dst, data=nuc_sum, overwrite=True) as m:
                    m.voxel_size = (ref_voxel, ref_voxel, ref_voxel)
                    m.header.origin = ref_origin
                    m.header.cella = ref_cella
                    m.update_header_stats()
                logger.info(f"Preserved nucleic-probability aggregate -> {nuc_dst}")
        except Exception as exc:
            logger.warning(f"Could not build nucleic-probability aggregate: {exc}")

    if keep_nucleic_classes:  # --include_nucleic: keep what a --resume run needs
        for cls in NUCLEIC_CLASSES:
            src = os.path.join(stage, f"chain_{cls}_prob.mrc")
            dst = os.path.join(output_folder, f"chain_{cls}_prob.mrc")
            if os.path.exists(src):
                shutil.copy2(src, dst)
                logger.info(f"Preserved {cls} probability map -> {dst}")

    for dirname in ("1st_stage_detection", "2nd_stage_detection"):
        dirpath = os.path.join(output_folder, dirname)
        if os.path.isdir(dirpath):
            cleaned_size += _dir_size(dirpath)
            shutil.rmtree(dirpath)
            logger.info(f"Removed {dirpath}")

    cleaned_mb = cleaned_size / (1024 * 1024)
    logger.info(f"CryoREAD intermediate cleanup freed {cleaned_mb:.1f} MB")


def _dir_size(path):
    """Return total size of all files in a directory tree in bytes."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def _load_revised_contour_from_txt(txt_path, aggressive=False):
    """Load revised contour value from gmm_mask output txt file. Returns (revised_contour, mask_percent) or None if parse fails."""
    try:
        with open(txt_path) as f:
            content = f.read()
        revised_contour = None
        revised_contour_agg = None
        mask_percent = None
        for line in content.strip().split("\n"):
            if line.startswith("Revised contour (Aggressive):"):
                revised_contour_agg = float(line.split(":", 1)[1].strip())
            elif line.startswith("Revised contour:"):
                revised_contour = float(line.split(":", 1)[1].strip())
            elif line.startswith("Masked percentage:"):
                mask_percent = float(line.split(":", 1)[1].strip())
        if revised_contour_agg is None:
            revised_contour_agg = revised_contour
        contour = revised_contour_agg if aggressive else revised_contour
        if contour is not None and mask_percent is not None:
            return contour, mask_percent
    except (OSError, ValueError) as e:
        logger.debug(f"Could not load revised contour from {txt_path}: {e}")
    return None


def save_mrc(orig_map_path, data, out_path):
    with mrcfile.open(orig_map_path, permissive=True) as orig_map:
        assert orig_map.header is not None
        with mrcfile.new(out_path, data=data.astype(np.float32), overwrite=True) as mrc:
            mrc.voxel_size = orig_map.voxel_size
            assert mrc.header is not None
            mrc.header.nxstart = orig_map.header.nxstart  # type: ignore[union-attr]
            mrc.header.nystart = orig_map.header.nystart  # type: ignore[union-attr]
            mrc.header.nzstart = orig_map.header.nzstart  # type: ignore[union-attr]
            mrc.header.origin = orig_map.header.origin  # type: ignore[union-attr]
            mrc.header.mapc = orig_map.header.mapc  # type: ignore[union-attr]
            mrc.header.mapr = orig_map.header.mapr  # type: ignore[union-attr]
            mrc.header.maps = orig_map.header.maps  # type: ignore[union-attr]
            mrc.update_header_stats()
            mrc.update_header_from_data()
            mrc.flush()


def gen_features(map_array):
    non_zero_data = map_array[np.nonzero(map_array)]
    data_normalized = (map_array - map_array.min()) * 2 / (
        map_array.max() - map_array.min()
    ) - 1
    local_grad_norm = rank.gradient(img_as_ubyte(data_normalized), ball(3))
    local_grad_norm = local_grad_norm[np.nonzero(map_array)]
    local_grad_norm = (local_grad_norm - local_grad_norm.min()) / (
        local_grad_norm.max() - local_grad_norm.min()
    )
    non_zero_data_normalized = (non_zero_data - non_zero_data.min()) / (
        non_zero_data.max() - non_zero_data.min()
    )

    # stack the flattened data and gradient
    local_grad_norm = np.reshape(local_grad_norm, (-1, 1))
    non_zero_data_normalized = np.reshape(non_zero_data_normalized, (-1, 1))
    features = np.hstack((non_zero_data_normalized, local_grad_norm))

    return features


def noise_component(means, use_grad):
    """Index of the GMM noise component from the fitted means (columns: density, then gradient).

    With the gradient feature the noise component is the one with the lowest mean gradient: the spike of voxels at
    gradient 0, below the 8-bit midrange. Without it, the one with the lowest mean density. The lowest-density rule
    (used for both until 2026-10-27, ticket 55) put the map maximum in the noise component of three high-res maps,
    so the conservative contour equalled the map maximum and the refinement masks came out empty; on every other
    map checked the two rules pick the same component."""
    means = np.asarray(means)
    if use_grad and means.shape[1] > 1:
        return int(np.argmin(means[:, 1]))
    return int(np.argmin(np.abs(means[:, 0])))


def fit_mixture(data, n_components, n_init, gmm_fit="gmm", hist_bins=1024):
    """Fit the Gaussian mixture of one contour stage by maximum likelihood (EM run to convergence) and log its
    iterations, convergence and fit time. Full covariance, k-means init, seed 0, at most 500 iterations, best of
    n_init starts; tol is 1e-2 / n_samples because GaussianMixture stops on the per-sample log-likelihood gain.

    With gmm_fit "hist" the same model is fitted to the binned features (hist_gmm.py)."""
    t0 = time.perf_counter()
    if gmm_fit == "hist":
        g = hist_gmm.HistogramGMM(n_components, bins=hist_bins, n_init=n_init, random_state=0).fit(data)
    else:
        g = mixture.GaussianMixture(
            n_components=n_components, covariance_type="full", max_iter=500, n_init=n_init,
            tol=1e-2 / len(data), random_state=0,
        )
        g.fit(data)
    logger.info(
        f"FITSTAT n_components={n_components} n_samples={len(data)} n_iter={g.n_iter_} "
        f"converged={g.converged_} fit_seconds={time.perf_counter() - t0:.3f}"
    )
    return g


def gmm_mask(
    input_map_path,
    output_folder,
    num_components=2,
    use_grad=False,
    n_init=1,
    plot_all=False,
    morph_radius=3,
    mask_diameter=95,
    aggressive=False,
    gmm_fit="gmm",
    hist_bins=1024,
):
    logger.info(f"Input map path: {input_map_path}")
    logger.info(f"Output folder: {output_folder}")

    os.makedirs(output_folder, exist_ok=True)

    logger.info("Opening map file")

    with mrcfile.open(input_map_path, permissive=True) as mrc:
        assert mrc.header is not None
        assert mrc.data is not None  # type: ignore[union-attr]
        map_data = mrc.data.copy()
    data_zoomed = None
    non_zero_data_normalized_zoomed = None
    preds = None

    # generate a spherical mask to mitigate artifacts from padding skip
    if mask_diameter != 0:
        logger.info(
            f"Applying spherical mask with a diameter of {mask_diameter} % of smallest dimension"
        )
        sphere_mask = create_spherical_mask(map_data.shape, radius=mask_diameter)
        map_data = np.where(sphere_mask, map_data, 0)

    logger.info(f"Input map shape: {map_data.shape}")

    inside = map_data[sphere_mask] if mask_diameter != 0 else map_data
    if inside.max() == inside.min():
        raise ValueError(
            f"{input_map_path} is flat: every voxel inside the mask sphere is {inside.max()}, so there is no "
            "density to fit a contour to. An empty class from RELION Class3D gives such a map."
        )

    # apply spherical mask
    non_zero_data = map_data[np.nonzero(map_data)]

    data_normalized = (map_data - map_data.min()) * 2 / (
        map_data.max() - map_data.min()
    ) - 1

    logger.info(f"Non-zero data shape: {non_zero_data.shape}")

    # Zooming to handling large maps
    if len(non_zero_data) >= 5e6:
        logger.warning("Map is too large, resizing...")

        # resample
        zoom_factor = (2e6 / len(non_zero_data)) ** (1 / 3)
        logger.info(f"Resample with zoom factor: {zoom_factor}")

        map_data_zoomed = zoom(
            map_data, zoom_factor, order=3, mode="grid-constant", grid_mode=False
        )
        # The cubic spline rings outside the spherical pre-mask (values near 0, gradient 0) where the
        # full-resolution array is exactly 0; re-mask the zoomed array by its own sphere so the fit
        # array holds only voxels the predict array also has.
        if mask_diameter != 0:
            map_data_zoomed = np.where(
                create_spherical_mask(map_data_zoomed.shape, radius=mask_diameter), map_data_zoomed, 0
            ).astype(map_data_zoomed.dtype, copy=False)
        # Scale the fit array with the full-resolution array's constants, so one density value
        # has one feature value in the array the GMM is fitted on and the one it predicts on.
        # (cubic over- and undershoot leaves the full-resolution range; img_as_ubyte refuses values
        # past +-1, so the image the gradient is taken on is clipped to that range)
        data_normalized_zoomed = np.clip((map_data_zoomed - map_data.min()) * 2 / (
            map_data.max() - map_data.min()
        ) - 1, -1, 1)
        non_zero_data_zoomed = map_data_zoomed[np.nonzero(map_data_zoomed)]

        logger.info(f"Shape after resample: {data_normalized_zoomed.shape}")

        logger.info("Calculating gradient")
        local_grad_norm_zoomed = rank.gradient(
            img_as_ubyte(data_normalized_zoomed), ball(3)
        )
        local_grad_norm_zoomed = local_grad_norm_zoomed[np.nonzero(map_data_zoomed)]
        local_grad_norm_zoomed = (
            local_grad_norm_zoomed - local_grad_norm_zoomed.min()
        ) / (local_grad_norm_zoomed.max() - local_grad_norm_zoomed.min())

        non_zero_data_normalized_zoomed = (
            non_zero_data_zoomed - non_zero_data.min()
        ) / (non_zero_data.max() - non_zero_data.min())

        local_grad_norm_zoomed = np.reshape(local_grad_norm_zoomed, (-1, 1))
        non_zero_data_normalized_zoomed = np.reshape(
            non_zero_data_normalized_zoomed, (-1, 1)
        )
        data_zoomed = np.hstack(
            (non_zero_data_normalized_zoomed, local_grad_norm_zoomed)
        )

    # calculate Gaussian gradient norm
    local_grad_norm = rank.gradient(img_as_ubyte(data_normalized), ball(3))
    local_grad_norm = local_grad_norm[np.nonzero(map_data)]

    # min-max normalization
    local_grad_norm = (local_grad_norm - local_grad_norm.min()) / (
        local_grad_norm.max() - local_grad_norm.min()
    )
    non_zero_data_normalized = (non_zero_data - non_zero_data.min()) / (
        non_zero_data.max() - non_zero_data.min()
    )

    # stack the flattened data and gradient
    local_grad_norm = np.reshape(local_grad_norm, (-1, 1))
    non_zero_data_normalized = np.reshape(non_zero_data_normalized, (-1, 1))
    data = np.hstack((non_zero_data_normalized, local_grad_norm))

    logger.info("Fitting GMM")

    # fit the GMM
    # A fitted component can be left with no voxel assigned to it (a collapse),
    # so we need to handle cases where fewer components than requested are returned
    # If components collapse, automatically retry with one extra component

    # Use gradient as feature or not
    if use_grad:
        data_to_fit = data_zoomed if len(non_zero_data) >= 5e6 else data
        data_to_predict = data
    else:
        data_to_fit = (
            non_zero_data_normalized_zoomed
            if len(non_zero_data) >= 5e6
            else non_zero_data_normalized
        )
        data_to_predict = non_zero_data_normalized

    effective_num_components = num_components
    max_retries = 1
    retry_count = 0
    g = None
    preds = None

    while retry_count <= max_retries:
        logger.info(
            f"Fitting feature shape: {data_to_fit.shape} with {effective_num_components} components"  # type: ignore[union-attr]
        )
        g = fit_mixture(data_to_fit, effective_num_components, n_init, gmm_fit, hist_bins)

        # Check if the GMM collapsed any components
        n_components_found = len(np.unique(g.predict(data_to_fit)))
        if n_components_found < effective_num_components:
            logger.warning(
                f"GMM collapsed components: requested {effective_num_components}, found {n_components_found}"
            )
            if retry_count < max_retries:
                effective_num_components += 1
                retry_count += 1
                logger.info(f"Retrying with {effective_num_components} components")
                continue
            else:
                logger.warning(
                    f"Components still collapsed after retry. Using {n_components_found} components found."
                )
        else:
            logger.info(f"Successfully fitted {n_components_found} components")

        # Predict on full-res data (may differ from fit data when map was resized)
        logger.info(f"Predicting, feature shape: {data_to_predict.shape}")
        preds = g.predict(data_to_predict)
        ind_noise = noise_component(g.means_, use_grad)
        noise_comp = map_data[np.nonzero(map_data)][preds == ind_noise]

        # Empty noise component can occur when full-res prediction differs from fit data
        if noise_comp.size == 0:
            if retry_count < max_retries:
                logger.warning(
                    "GMM noise component is empty on full-res prediction; retrying with extra component"
                )
                effective_num_components += 1
                retry_count += 1
                logger.info(f"Retrying with {effective_num_components} components")
                continue
            else:
                logger.warning(
                    "GMM noise component is empty; using minimum non-zero density as revised contour"
                )
                revised_contour = np.min(map_data[np.nonzero(map_data)])
                break
        else:
            revised_contour = np.max(noise_comp)
            if revised_contour < 0 and retry_count < max_retries:
                logger.warning(
                    f"Revised contour ({revised_contour:.4f}) is negative; retrying with extra component"
                )
                effective_num_components += 1
                retry_count += 1
                logger.info(f"Retrying with {effective_num_components} components")
                continue
            break

    if g is None or preds is None:  # type: ignore[possibly-undefined]
        raise RuntimeError("GMM fitting did not produce results")

    # plot the histogram
    if plot_all:
        fig, ax = plt.subplots(1, 1, figsize=(10, 3))  # type: ignore
        assert isinstance(ax, plt.Axes)
        all_datas = []
        assert preds is not None
        assert g is not None  # type: ignore[possibly-undefined]
        unique_preds = np.unique(preds)
        for pred in unique_preds:
            mask = np.zeros_like(map_data)
            mask[np.nonzero(map_data)] = preds == pred
            masked_map_data = map_data * mask
            new_data_non_zero = masked_map_data[np.nonzero(masked_map_data)]
            all_datas.append(new_data_non_zero.flatten())
            mean = np.mean(new_data_non_zero)
            ax.axvline(mean, linestyle="--", color="k", label=f"Mean_{pred}")  # type: ignore[attr-defined]
        # Use actual number of components found for labels
        labels = [f"Component {i}" for i in range(len(unique_preds))]
        ax.hist(  # type: ignore[attr-defined]
            all_datas,
            alpha=0.5,
            bins=256,
            density=True,
            log=True,
            label=labels,
            stacked=True,
        )
        ax.set_yscale("log")  # type: ignore[attr-defined]
        ax.legend(loc="upper right")  # type: ignore[attr-defined]
        ax.set_xlabel("Map Density Value")  # type: ignore[attr-defined]
        ax.set_ylabel("Density (log scale)")  # type: ignore[attr-defined]
        ax.set_title("Stacked Histogram by Component")  # type: ignore[attr-defined]
        fig.tight_layout()  # type: ignore[attr-defined]
        fig.savefig(  # type: ignore[attr-defined]
            os.path.join(
                output_folder, Path(input_map_path).stem + "_hist_by_components.png"
            )
        )  # type: ignore[attr-defined]

    # the noise component: lowest mean gradient (lowest mean density without the gradient feature)
    ind_noise = noise_component(g.means_, use_grad)  # type: ignore[possibly-undefined, union-attr]

    if use_grad and g.means_.shape[1] > 1:  # type: ignore[possibly-undefined, union-attr]
        logger.debug(
            f"Means: {g.means_.shape}, density={g.means_[:, 0]}, gradient={g.means_[:, 1]}"  # type: ignore[possibly-undefined]
        )
    else:
        logger.debug(f"Means: {g.means_.shape}, density={g.means_[:, 0]}")  # type: ignore[possibly-undefined, union-attr]

    # generate a mask to keep only the component without the noise
    mask = np.zeros_like(map_data)
    mask[np.nonzero(map_data)] = preds != ind_noise  # type: ignore[union-attr]

    noise_comp = map_data[np.nonzero(map_data)][preds == ind_noise]  # type: ignore[union-attr]
    if noise_comp.size == 0:
        logger.warning(
            "GMM noise component is empty; using minimum non-zero density as revised contour"
        )
        revised_contour = np.min(map_data[np.nonzero(map_data)])
    else:
        revised_contour = np.max(noise_comp)

    prot_comp = map_data[np.nonzero(map_data)][preds != ind_noise]  # type: ignore[union-attr]

    logger.info(f"Revised contour: {revised_contour}")
    logger.info(f"Remaining mask region size in voxels: {np.count_nonzero(mask)}")

    # use closing then opening to remove small holes
    mask = closing(mask.astype(bool), ball(morph_radius))
    mask = opening(mask.astype(bool), ball(morph_radius))
    masked_map_data = map_data * mask
    new_data_non_zero = masked_map_data[np.nonzero(masked_map_data)]

    # calculate new gradient norm
    new_fit_data = gen_features(masked_map_data)
    logger.info(f"Fitting feature shape: {new_fit_data.shape}")

    # fit the GMM again on the new data (aggressive masking)
    # Use adaptive component selection here too
    effective_num_components_2 = 2
    max_retries_2 = 1
    retry_count_2 = 0

    while retry_count_2 <= max_retries_2:
        logger.info(f"Fitting second GMM with {effective_num_components_2} components")
        g2 = fit_mixture(new_fit_data, effective_num_components_2, n_init, gmm_fit, hist_bins)

        # Check if components collapsed
        n_components_found_2 = len(np.unique(g2.predict(new_fit_data)))
        if n_components_found_2 < effective_num_components_2:
            logger.warning(
                f"Second GMM collapsed components: requested {effective_num_components_2}, found {n_components_found_2}"
            )
            if retry_count_2 < max_retries_2:
                effective_num_components_2 += 1
                retry_count_2 += 1
                logger.info(
                    f"Retrying second GMM with {effective_num_components_2} components"
                )
                continue
            else:
                logger.warning(
                    f"Second GMM components still collapsed after retry. Using {n_components_found_2} components found."
                )
        else:
            logger.info(
                f"Successfully fitted second GMM with {n_components_found_2} components"
            )
        break

    if g2 is None:  # type: ignore[possibly-undefined]
        raise RuntimeError("Second GMM fitting did not produce results")

    assert g2 is not None  # type: ignore[possibly-undefined]

    # predict the new data
    new_preds = g2.predict(new_fit_data)  # type: ignore[union-attr]
    ind_noise_second = np.argmin(g2.covariances_[:, 0, 0].flatten())  # type: ignore[union-attr]
    noise_comp_2 = masked_map_data[np.nonzero(masked_map_data)][
        new_preds == ind_noise_second
    ]
    prot_comp_2 = masked_map_data[np.nonzero(masked_map_data)][
        new_preds != ind_noise_second
    ]
    if noise_comp_2.size == 0:
        logger.warning(
            "Second GMM noise component is empty; using revised_contour from first GMM"
        )
        revised_contour_agg = revised_contour
    else:
        revised_contour_agg = np.max(noise_comp_2)

    logger.info(f"Revised contour (Aggressive): {revised_contour_agg:.3f}")

    # plot the second (aggressive) GMM decomposition: stacked histogram by component
    if plot_all:
        fig, ax = plt.subplots(figsize=(10, 3))  # type: ignore
        md = masked_map_data[np.nonzero(masked_map_data)]
        uniq = np.unique(new_preds)
        comps = [md[new_preds == k] for k in uniq]
        labels = ["trimmed (lower-variance)" if k == ind_noise_second else "core protein" for k in uniq]
        colors = ["#8A8A8A" if k == ind_noise_second else "#009E73" for k in uniq]
        ax.hist(comps, bins=256, density=True, log=True, stacked=True, alpha=0.7,
                label=labels, color=colors)  # type: ignore[attr-defined]
        ax.axvline(revised_contour, ls="--", color="k", lw=1.5, label="Conservative")  # type: ignore[attr-defined]
        ax.axvline(revised_contour_agg, ls=":", color="#D55E00", lw=2, label="Aggressive")  # type: ignore[attr-defined]
        ax.set_yscale("log")  # type: ignore[attr-defined]
        ax.legend(loc="upper right")  # type: ignore[attr-defined]
        ax.set_xlabel("Map Density Value")  # type: ignore[attr-defined]
        ax.set_ylabel("Density (log scale)")  # type: ignore[attr-defined]
        ax.set_title("Aggressive re-fit: stacked histogram by component")  # type: ignore[attr-defined]
        fig.tight_layout()  # type: ignore[attr-defined]
        fig.savefig(  # type: ignore[attr-defined]
            os.path.join(output_folder, Path(input_map_path).stem + "_hist_aggressive_by_components.png")
        )
        plt.close(fig)

    mask_percent = np.count_nonzero(masked_map_data > 1e-8) / np.count_nonzero(
        map_data > 1e-8
    )

    # save the new data
    # save_mrc(input_map_path, masked_map_data, os.path.join(output_folder, Path(input_map_path).stem + "_mask.mrc"))
    agg_mask = np.zeros_like(map_data)
    agg_mask[np.nonzero(masked_map_data)] = new_preds != ind_noise_second

    # Apply the same morphological operations to the aggressive mask
    agg_mask = closing(agg_mask.astype(bool), ball(morph_radius))
    agg_mask = opening(agg_mask.astype(bool), ball(morph_radius))

    save_mrc(input_map_path, mask, os.path.join(output_folder, "prot_mask.mrc"))
    save_mrc(
        input_map_path,
        agg_mask,
        os.path.join(output_folder, "prot_mask_aggressive.mrc"),
    )

    # plot the histogram
    plt.style.use("seaborn-v0_8-whitegrid")  # Use modern seaborn style
    fig, ax = plt.subplots(figsize=(12, 5))  # type: ignore
    assert isinstance(ax, plt.Axes)

    # Plot histograms with better colors
    ax.hist(
        non_zero_data.flatten(),
        bins=256,
        density=False,
        log=True,
        color="#3498db",
        alpha=0.7,
        label="Original",
    )
    ax.hist(
        new_data_non_zero.flatten(),
        bins=256,
        density=False,
        log=True,
        color="#e74c3c",
        alpha=0.7,
        label="Masked",
    )

    # Add contour lines with better visibility
    ax.axvline(
        revised_contour,
        label="Revised Contour (Conservative)",
        linestyle="dashed",
        color="#2c3e50",
        linewidth=2,
    )
    ax.axvline(
        revised_contour_agg,
        label="Revised Contour (Aggressive)",
        linestyle="dotted",
        color="#27ae60",
        linewidth=2,
    )

    # Improve labels and formatting
    ax.set_xlabel("Density Value", fontsize=12)
    ax.set_ylabel("Frequency (log scale)", fontsize=12)
    ax.set_title(
        f"Density Distribution: {Path(input_map_path).stem}",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.tick_params(axis="both", labelsize=10)

    # Improve legend
    ax.legend(loc="upper right", frameon=True, fancybox=True, shadow=True, fontsize=10)

    # Tight layout and save with higher DPI
    fig.tight_layout()  # type: ignore[attr-defined]
    plt.savefig(
        os.path.join(output_folder, Path(input_map_path).stem + "_hist_overall.png"),
        dpi=300,
    )
    plt.close(fig)  # Close the figure to free memory
    out_txt = os.path.join(
        output_folder, Path(input_map_path).stem + "_revised_contour.txt"
    )

    with open(out_txt, "w") as f:
        f.write(f"Revised contour: {revised_contour}\n")
        f.write(f"Revised contour (Aggressive): {revised_contour_agg}\n")
        f.write(f"Masked percentage: {mask_percent}\n")

    # return revised contour level and mask percent
    if aggressive:
        return revised_contour_agg, mask_percent
    return revised_contour, mask_percent


def build_parser():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i", "--input_map_path", type=str, required=True, help="The input map path"
    )
    parser.add_argument(
        "-o", "--output_folder", type=str, required=True, help="The output folder"
    )
    parser.add_argument(
        "-g",
        "--gpu_id",
        type=str,
        required=False,
        help="The gpu id for cryoREAD prediction (required if -r is specified)",
    )
    parser.add_argument(
        "-p",
        "--plot_all",
        action="store_true",
        help="Draw a plot for each of the components",
    )
    parser.add_argument(
        "-n",
        "--num_components",
        type=int,
        default=2,
        help="Number of components for mixture model, default is 2",
    )
    parser.add_argument(
        "-r",
        "--refinement_mask",
        action="store_true",
        help="Generate more fine-grained mask for refinement",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        default=8,
        help="The batch size for cryoREAD prediction, default is 8",
    )
    parser.add_argument(
        "-m",
        "--morph_radius",
        type=int,
        default=3,
        help="The radius for morphological operations (opening, closing), default is 3",
    )
    parser.add_argument(
        "-d",
        "--mask_diameter",
        type=int,
        default=95,
        choices=range(0, 101),
        help="The diameter of the mask in percentage to the shortest dimension of the map (from 0 to 100), set to 0 to disable, default is 95",
    )
    parser.add_argument(
        "-a",
        "--aggressive",
        action="store_true",
        help="Use more aggressive mask cutoff when using GMM mask",
    )
    parser.add_argument(
        "--gmm_fit",
        choices=("gmm", "hist"),
        default="gmm",
        help="How the two contour mixtures are fitted: gmm (GaussianMixture on every voxel, default) or hist (the "
        "same mixture fitted by EM to the density binned into --hist_bins bins, gradient exact)",
    )
    parser.add_argument("--hist_bins", type=int, default=1024, help="Density bins for --gmm_fit hist, default is 1024")
    parser.add_argument(
        "-c",
        "--cutoff_prob",
        type=float,
        default=0.3,
        help="The cutoff probability for the CryoREAD refinement mask, default is 0.3",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing GMM/CryoREAD outputs; skip steps whose outputs already exist",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument(
        "--include_nucleic",
        dest="include_nucleic",
        action="store_true",
        default=True,
        help="Refinement mask (-r): also keep voxels whose CryoREAD sugar, phosphate or base "
        "probability exceeds --cutoff_prob, so nucleic-acid density is masked with the protein. "
        "This is the default (the paper's DeepMASC postprocessing mask); the flag is kept for older "
        "command lines. The same run also writes the refinement mask without the nucleic classes "
        "(prot_mask_nonucleic.mrc and prot_mask_nonucleic_resampled.mrc, and "
        "prot_mask_piece_nonucleic*.mrc with --piece_rule).",
    )
    parser.add_argument(
        "--protein_only",
        dest="include_nucleic",
        action="store_false",
        help="Refinement mask (-r): leave the CryoREAD nucleic-acid classes out (protein-only mask, "
        "the default of earlier versions)",
    )
    parser.add_argument(
        "--refine_cut",
        choices=REFINE_CUTS,
        default="conservative",
        help="Refinement mask (-r): how the uncut CryoREAD mask is cut. conservative (default): keep its "
        "voxels, resampled to the input map grid, that lie inside the conservative mask prot_mask.mrc; "
        "density: keep its voxels whose density exceeds the conservative contour, on the CryoREAD grid "
        "(the cut of earlier versions); none: no cut. prot_mask_final.mrc is on the CryoREAD grid and "
        "holds the uncut mask for conservative and none; prot_mask_final_resampled.mrc holds the cut mask.",
    )
    parser.add_argument(
        "--refine_cut_closing",
        action="store_true",
        help="Refinement mask (-r): close the cut mask with a ball of radius --refine_cut_closing_radius (default 3 "
        "voxels) or --refine_cut_closing_radius_a (in A) and keep "
        "the result inside the uncut mask. The closing runs on the grid of the cut: the CryoREAD grid for "
        "--refine_cut density, the input map grid for conservative. Default off.",
    )
    parser.add_argument(
        "--refine_cut_closing_radius",
        type=int,
        default=3,
        help="Radius of --refine_cut_closing in voxels of the grid it runs on, default is 3",
    )
    parser.add_argument(
        "--refine_cut_closing_radius_a",
        type=float,
        default=None,
        help="Radius of --refine_cut_closing in A, in place of --refine_cut_closing_radius: divided by "
        "the voxel size of the grid the closing runs on (the CryoREAD grid, mask_protein.mrc, for "
        "--refine_cut density; the input map for conservative) and rounded",
    )
    parser.add_argument(
        "--prob_opening_radius",
        type=int,
        default=None,
        help="Refinement mask (-r): radius of the opening of the CryoREAD probability mask "
        "(probability > --cutoff_prob), default is --morph_radius",
    )
    parser.add_argument(
        "--prob_closing_radius",
        type=int,
        default=None,
        help="Refinement mask (-r): radius of the closing after that opening, default is --morph_radius",
    )
    parser.add_argument(
        "--piece_rule",
        action="store_true",
        help="Refinement mask (-r): also write the piece-rule variant (prot_mask_piece.mrc and "
        "prot_mask_piece_resampled.mrc). Instead of dropping the voxels at or below the conservative "
        "GMM contour, it keeps, whole, every 26-connected piece of the uncut mask that holds a voxel "
        "above it. The primary mask (prot_mask_final*.mrc) is unchanged. Default off.",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if not args.include_nucleic and not args.refinement_mask:
        logger.warning("--protein_only only affects the refinement mask (-r); ignored without -r")
    if args.piece_rule and not args.refinement_mask:
        logger.warning("--piece_rule only affects the refinement mask (-r); ignored without -r")
    if args.piece_rule and args.refinement_mask and args.aggressive:
        parser.error("--piece_rule keeps pieces holding a voxel above the conservative contour; "
                     "it cannot be combined with -a/--aggressive")

    # Opening and closing radii of the CryoREAD probability mask (-r); default -m
    opening_radius = args.morph_radius if args.prob_opening_radius is None else args.prob_opening_radius
    prob_closing_radius = args.morph_radius if args.prob_closing_radius is None else args.prob_closing_radius
    if args.refine_cut_closing and args.refine_cut == "none":
        logger.warning("--refine_cut_closing does nothing with --refine_cut none (a closing kept inside "
                       "the uncut mask is the uncut mask); ignored")
        args.refine_cut_closing = False
    if args.refine_cut_closing_radius_a is not None and not args.refine_cut_closing:
        logger.warning("--refine_cut_closing_radius_a only affects --refine_cut_closing; ignored")

    # Validate that gpu_id is provided when refinement_mask is enabled
    if args.refinement_mask and args.gpu_id is None:
        parser.error("-g/--gpu_id is required when -r/--refinement_mask is specified")

    # Fail fast: Chimera resampling runs only after GMM + CryoREAD. Missing
    # binary would otherwise waste that work (https://github.com/AntiMatter568/DeepMASC/issues/24).
    if args.refinement_mask and shutil.which("chimera") is None:
        parser.error(
            "UCSF Chimera is required for -r/--refinement_mask (mask resampling) "
            "but 'chimera' was not found in PATH. Install Chimera and ensure the "
            "command is available (activate the Chimera environment or add it to PATH)."
        )

    final_out_mask_path = os.path.join(args.output_folder, "prot_mask_final.mrc")
    piece_out_mask_path = os.path.join(args.output_folder, PIECE_MASK_FILE)
    nonucleic_out_mask_path = os.path.join(args.output_folder, NONUCLEIC_MASK_FILE)
    nonucleic_piece_out_mask_path = os.path.join(args.output_folder, NONUCLEIC_PIECE_MASK_FILE)
    piece_mask = None
    nonucleic_mask = None
    nonucleic_piece_mask = None
    cryoread_ran = False

    input_map_path = os.path.abspath(args.input_map_path)
    output_folder = os.path.abspath(args.output_folder)

    # Resume: skip GMM if outputs already exist
    revised_contour_txt = os.path.join(
        output_folder, Path(input_map_path).stem + "_revised_contour.txt"
    )
    gmm_outputs_exist = (
        os.path.exists(os.path.join(output_folder, "prot_mask.mrc"))
        and os.path.exists(os.path.join(output_folder, "prot_mask_aggressive.mrc"))
        and os.path.exists(revised_contour_txt)
    )
    if args.resume and gmm_outputs_exist:
        loaded = _load_revised_contour_from_txt(
            revised_contour_txt, aggressive=args.aggressive
        )
        if loaded is not None:
            revised_contour, mask_percent = loaded
            logger.info(
                f"Resuming: loaded revised contour from {revised_contour_txt} (contour={revised_contour:.4f})"
            )
        else:
            revised_contour, mask_percent = gmm_mask(
                input_map_path=input_map_path,
                output_folder=output_folder,
                num_components=args.num_components,
                use_grad=True,
                n_init=3,
                plot_all=args.plot_all,
                morph_radius=args.morph_radius,
                mask_diameter=args.mask_diameter,
                aggressive=args.aggressive,
                gmm_fit=args.gmm_fit,
                hist_bins=args.hist_bins,
            )
    else:
        revised_contour, mask_percent = gmm_mask(
            input_map_path=input_map_path,
            output_folder=output_folder,
            num_components=args.num_components,
            use_grad=True,
            n_init=3,
            plot_all=args.plot_all,
            morph_radius=args.morph_radius,
            mask_diameter=args.mask_diameter,
            aggressive=args.aggressive,
            gmm_fit=args.gmm_fit,
            hist_bins=args.hist_bins,
        )

    if args.refinement_mask:
        # The protein-probability map may live in the CryoREAD intermediate dir (fresh run)
        # or at the top level (preserved by _cleanup_cryoread_intermediates on a prior run).
        prob_in_stage = os.path.join(
            output_folder, "2nd_stage_detection", "chain_protein_prob.mrc"
        )
        existing_prob = find_cryoread_prob(output_folder, "protein")
        if (
            args.resume
            and existing_prob is not None
            and args.include_nucleic
            and not nucleic_probs_available(output_folder)
        ):
            logger.info(
                "Resuming: nucleic-acid class maps missing, re-running CryoREAD for --include_nucleic"
            )
            existing_prob = None
        if args.resume and existing_prob is not None:
            logger.info(
                f"Resuming: skipping CryoREAD, using existing {existing_prob}"
            )
            cryoread_prob_path = existing_prob
        else:
            if not run_cryoREAD(
                mrc_path=input_map_path,
                output_folder=output_folder,
                batch_size=args.batch_size,
                gpu_id=args.gpu_id,
                contour_level=revised_contour,
                debug=args.debug,
            ):
                logger.error("CryoREAD failed to run, please check the log file")
                exit(1)
            cryoread_prob_path = prob_in_stage
            cryoread_ran = True

        # load the mask
        with mrcfile.open(cryoread_prob_path, permissive=True) as mrc:
            protein_prob = mrc.data.copy()  # type: ignore[union-attr]
        # binarize the protein probability map and clean it with opening/closing; with
        # --include_nucleic, add the nucleic classes after the morphology
        nucleic = load_nucleic_probs(output_folder) if args.include_nucleic else None
        mask = build_refinement_mask(
            protein_prob, args.cutoff_prob, opening_radius, nucleic, closing_radius=prob_closing_radius
        )
        # The closing after the cut runs on the grid of the cut: the CryoREAD grid for the
        # density cut, the input map grid for the conservative cut
        cut_closing_radius = None
        if args.refine_cut_closing:
            grid_path = (
                input_map_path if args.refine_cut == "conservative"
                else os.path.join(output_folder, "mask_protein.mrc")
            )
            with mrcfile.open(grid_path, permissive=True, header_only=True) as grid:
                cut_closing_radius = closing_radius_voxels(
                    args.refine_cut_closing_radius, args.refine_cut_closing_radius_a, grid.voxel_size
                )
            logger.info(f"Closing after the {args.refine_cut} cut with ball({cut_closing_radius}) on {grid_path}")
        cryoread_closing = cut_closing_radius if args.refine_cut == "density" else None
        map_closing = cut_closing_radius if args.refine_cut == "conservative" else None

        # Density-contour fix: CryoREAD predicts protein-probability over the whole
        # density>0 region (segment_map runs with contour=0), not the input contour,
        # so it can place spurious "floating blobs" in low-density solvent. Drop mask
        # voxels at or below the GMM conservative contour (revised_contour) to remove
        # those solvent floaters, while keeping all genuine protein density (any number
        # of separate domains/chains — no single-connected-component assumption).
        # With --piece_rule the piece-rule variant is made from the same uncut mask.
        # Which cut is made is set by --refine_cut (default: the conservative cut, on the input
        # map grid after the resample).
        mask, piece_mask = refinement_cut_variants(
            mask, load_input_segment(output_folder), revised_contour, args.piece_rule,
            args.refine_cut, cryoread_closing,
        )
        if piece_mask is None:
            remove_piece_outputs(output_folder)
        # With --include_nucleic the same run also makes the masks without the nucleic classes
        if args.include_nucleic:
            nonucleic_mask, nonucleic_piece_mask = nucleic_off_variants(
                protein_prob, args.cutoff_prob, opening_radius,
                load_input_segment(output_folder), revised_contour, piece_rule=args.piece_rule,
                closing_radius=prob_closing_radius, cut=args.refine_cut, cut_closing_radius=cryoread_closing,
            )
        if nonucleic_mask is None:
            remove_nucleic_off_outputs(output_folder)
        elif nonucleic_piece_mask is None:
            remove_nucleic_off_outputs(output_folder, piece_only=True)

        # save the mask. Use mask_protein.mrc as header source (NOT input.mrc):
        # mask_protein.mrc has the correct crop-offset origin propagated from
        # segment_map; input.mrc is the full uncropped input with origin=(0,0,0)
        # and would cause Chimera resample to place the sub-box at the wrong
        # global position. See investigation of DEEPMASC alignment bug 2026-05-14.
        save_mrc(os.path.join(output_folder, "mask_protein.mrc"), mask, final_out_mask_path)
        if piece_mask is not None:
            save_mrc(os.path.join(output_folder, "mask_protein.mrc"), piece_mask, piece_out_mask_path)
        if nonucleic_mask is not None:
            save_mrc(os.path.join(output_folder, "mask_protein.mrc"), nonucleic_mask, nonucleic_out_mask_path)
        if nonucleic_piece_mask is not None:
            save_mrc(
                os.path.join(output_folder, "mask_protein.mrc"), nonucleic_piece_mask, nonucleic_piece_out_mask_path
            )

    else:
        if args.aggressive:
            shutil.copy(
                os.path.join(output_folder, "prot_mask_aggressive.mrc"),
                final_out_mask_path,
            )
        else:
            shutil.copy(
                os.path.join(output_folder, "prot_mask.mrc"), final_out_mask_path
            )

    # Resample the final mask to match the original input map when refinement_mask is enabled.
    # A resampled mask is reused on --resume only if CryoREAD did not run again in this call.
    if args.refinement_mask:
        reuse_resampled = args.resume and not cryoread_ran
        final_out_mask_path_resampled = os.path.join(
            output_folder, "prot_mask_final_resampled.mrc"
        )
        map_step = map_grid_cut_step(output_folder, args.refine_cut, map_closing)
        resample_refinement_mask(
            final_out_mask_path,
            input_map_path,
            final_out_mask_path_resampled,
            refinement_settings_for(
                args.include_nucleic, args.cutoff_prob, opening_radius, prob_closing_radius,
                args.refine_cut, cut_closing_radius,
            ),
            REFINEMENT_SETTINGS_FILE,
            reuse_resampled,
            map_step,
        )
        if piece_mask is not None:
            resample_refinement_mask(
                piece_out_mask_path,
                input_map_path,
                os.path.join(output_folder, PIECE_MASK_RESAMPLED_FILE),
                piece_rule_settings_for(args.include_nucleic, args.cutoff_prob, opening_radius, prob_closing_radius),
                REFINEMENT_PIECE_SETTINGS_FILE,
                reuse_resampled,
            )
        if nonucleic_mask is not None:
            resample_refinement_mask(
                nonucleic_out_mask_path,
                input_map_path,
                os.path.join(output_folder, NONUCLEIC_MASK_RESAMPLED_FILE),
                nucleic_off_settings_for(
                    args.cutoff_prob, opening_radius, closing_radius=prob_closing_radius,
                    cut=args.refine_cut, cut_closing_radius=cut_closing_radius,
                ),
                NONUCLEIC_SETTINGS_FILE,
                reuse_resampled,
                map_step,
            )
        if nonucleic_piece_mask is not None:
            resample_refinement_mask(
                nonucleic_piece_out_mask_path,
                input_map_path,
                os.path.join(output_folder, NONUCLEIC_PIECE_MASK_RESAMPLED_FILE),
                nucleic_off_settings_for(
                    args.cutoff_prob, opening_radius, piece_rule=True, closing_radius=prob_closing_radius
                ),
                NONUCLEIC_PIECE_SETTINGS_FILE,
                reuse_resampled,
            )
    else:
        # Create a symlink to indicate no resampling was done
        final_out_mask_path_resampled = os.path.join(
            output_folder, "prot_mask_final_resampled.mrc"
        )
        if os.path.exists(final_out_mask_path_resampled):
            os.remove(final_out_mask_path_resampled)
        os.symlink(os.path.abspath(final_out_mask_path), final_out_mask_path_resampled)

    # Clean up CryoREAD intermediate prediction files
    if args.refinement_mask:
        _cleanup_cryoread_intermediates(output_folder, keep_nucleic_classes=args.include_nucleic)
