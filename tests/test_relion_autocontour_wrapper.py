"""The contour.py command line the RELION AutoContour wrapper builds."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import contour  # noqa: E402
import gtf_relion4_run_autocontour as wrapper  # noqa: E402

RELION_ARGS = ["--o", "External/job020/", "--in_3dref", "Refine3D/job019/run_class001.mrc", "--j", "1"]


def _cmd(extra):
    args, _ = wrapper.build_parser().parse_known_args(RELION_ARGS + extra)
    return wrapper.build_contour_cmd(args, "/in/run_class001.mrc", "/out/job020", ROOT)


def _contour_args(cmd):
    """contour.py's parse of the command (without the interpreter and the script)."""
    return contour.build_parser().parse_args(cmd[2:])


def test_defaults_give_the_old_command_line():
    cmd = _cmd(["--refinement_mask", "True"])
    assert cmd == [
        wrapper.CONDA_PYTHON_PATH,
        str(ROOT / "contour.py"),
        "--input_map_path=/in/run_class001.mrc",
        "--output_folder=/out/job020",
        "--gpu=0",
        "--batch_size=4",
        "--num_components=2",
        "--morph_radius=3",
        "--mask_diameter=95",
        "--refinement_mask",
    ]
    a = _contour_args(cmd)
    assert a.refine_cut == "conservative" and not a.refine_cut_closing
    assert a.refine_cut_closing_radius == 3 and a.refine_cut_closing_radius_a is None
    assert a.prob_opening_radius is None and a.prob_closing_radius is None   # contour.py then uses -m 3
    assert a.include_nucleic   # the paper's postprocessing mask: nucleic acid masked with the protein


def test_density_cut_with_closing_3():
    cmd = _cmd(["--refinement_mask", "True", "--refine_cut", "density", "--refine_cut_closing", "True",
                "--refine_cut_closing_radius", "3"])
    assert cmd[-3:] == ["--refine_cut=density", "--refine_cut_closing_radius=3", "--refine_cut_closing"]
    a = _contour_args(cmd)
    assert a.refinement_mask and a.refine_cut == "density" and a.refine_cut_closing
    assert a.refine_cut_closing_radius == 3


def test_closing_false_and_other_radii_are_passed_through():
    cmd = _cmd(["--refine_cut_closing", "False", "--refine_cut_closing_radius_a", "4.5",
                "--prob_opening_radius", "2", "--prob_closing_radius", "4"])
    assert "--refine_cut_closing" not in cmd
    a = _contour_args(cmd)
    assert a.refine_cut_closing_radius_a == 4.5 and a.prob_opening_radius == 2 and a.prob_closing_radius == 4


def test_false_turns_the_boolean_options_off():
    args, _ = wrapper.build_parser().parse_known_args(
        RELION_ARGS + ["--refinement_mask", "False", "--aggressive", "False", "--debug", "False"])
    assert args.refinement_mask is False and args.aggressive is False and args.debug is False
    cmd = wrapper.build_contour_cmd(args, "/in/run_class001.mrc", "/out/job020", ROOT)
    assert "--refinement_mask" not in cmd and "--aggressive" not in cmd


def test_true_turns_the_boolean_options_on():
    cmd = _cmd(["--refinement_mask", "true", "--aggressive", "True"])
    a = _contour_args(cmd)
    assert a.refinement_mask and a.aggressive


def test_protein_only_is_passed_through():
    cmd = _cmd(["--refinement_mask", "True", "--protein_only", "True"])
    assert cmd[-1] == "--protein_only"
    assert not _contour_args(cmd).include_nucleic
    assert "--protein_only" not in _cmd(["--refinement_mask", "True", "--protein_only", "False"])


def test_plot_all_cutoff_prob_and_batch_size_are_passed_through():
    cmd = _cmd(["--refinement_mask", "True", "--plot_all", "True", "--cutoff_prob", "0.25", "--batch_size", "16"])
    a = _contour_args(cmd)
    assert a.plot_all and a.cutoff_prob == 0.25 and a.batch_size == 16


def test_unset_plot_all_and_cutoff_prob_keep_the_contour_defaults():
    cmd = _cmd(["--refinement_mask", "True", "--plot_all", "False"])
    assert not any(c.startswith(("--plot_all", "--cutoff_prob")) for c in cmd)
    assert _contour_args(cmd).cutoff_prob == 0.3
