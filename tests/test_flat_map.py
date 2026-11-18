"""contour.py stops with a clear message on a flat map, such as an empty RELION Class3D class (all zeros)."""
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contour  # noqa: E402


@pytest.mark.parametrize("value", [0.0, 0.7])
def test_a_flat_map_stops_with_a_clear_message(tmp_path, value):
    path = tmp_path / "flat.mrc"
    with mrcfile.new(path) as f:
        f.set_data(np.full((32, 32, 32), value, dtype=np.float32))
        f.voxel_size = 1.0
    with pytest.raises(ValueError, match="is flat"):
        contour.gmm_mask(input_map_path=str(path), output_folder=str(tmp_path / "out"), num_components=2,
                         use_grad=True, n_init=1)
