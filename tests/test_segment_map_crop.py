"""segment_map crops the map to the bounding box of its above-contour voxels, both end planes included: voxels
spanning indices a..b on an axis give b - a + 1 planes on that axis (the crop used to drop the last plane)."""
import sys
from pathlib import Path

import mrcfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CryoREAD"))
from data_processing.map_utils import segment_map  # noqa: E402


def test_segment_map_keeps_both_end_planes(tmp_path):
    data = np.zeros((20, 24, 28), dtype=np.float32)
    lo, hi = (3, 5, 7), (11, 16, 20)
    data[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = 0.5
    data[hi[0], hi[1], hi[2]] = 2.0  # the last voxel on every axis must survive the crop
    data[lo[0], lo[1], lo[2]] = 3.0
    src, out = tmp_path / "in.mrc", tmp_path / "seg.mrc"
    with mrcfile.new(src) as m:
        m.set_data(data)
        m.voxel_size = 1.0
    segment_map(str(src), str(out), contour=0)
    with mrcfile.open(out, permissive=True) as m:
        seg = np.array(m.data)
    assert seg.shape == tuple(b - a + 1 for a, b in zip(lo, hi))
    assert seg[0, 0, 0] == 3.0 and seg[-1, -1, -1] == 2.0
    assert np.array_equal(seg, data[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1])
