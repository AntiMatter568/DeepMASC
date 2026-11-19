"""Class selection scores each candidate against its protein mask made at the 0.30 protein-probability cutoff, the
same cutoff as the postprocessing mask (paper Methods; 24/25 on the KEK and EMPIAR-10673 tasks)."""
import ast
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1] / "CryoREAD" / "main.py"


def test_class_selection_masks_protein_at_0_30():
    calls = [n for n in ast.walk(ast.parse(MAIN.read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Gen_MaskProtein_map"]
    assert len(calls) == 1
    kw = {k.arg: ast.literal_eval(k.value) for k in calls[0].keywords}
    assert kw["threshold"] == 0.3
