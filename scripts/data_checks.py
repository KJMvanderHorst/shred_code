"""Data checks on the Nektar wake: shift-reflect symmetry errors at a few time shifts, and plain periodicity at the
shedding period (59 snapshots). Prints one compact JSON line.

    uv run python scripts/data_checks.py [data/cylinder_nektar_wake.mat]
"""
import json
import sys

import numpy as np

from get_shredded.data import load_nektar_data, mirror_symmetry_errors, nektar_point_coordinates
from get_shredded.runner import PROJECT_ROOT

SHIFTS = (0, 28, 29, 29.5, 30, 31, 59)


def main(path: str) -> dict:
    ys = np.unique(nektar_point_coordinates(path)[:, 1])
    u, n_cross, n_stream = load_nektar_data(path, "u")  # state: y fastest
    v, _, _ = load_nektar_data(path, "v")
    u, v = u.reshape(-1, n_stream, n_cross), v.reshape(-1, n_stream, n_cross)
    return {
        "y_grid_symmetric": bool(np.allclose(ys, -ys[::-1])),
        "snapshots": int(u.shape[0]),
        "periodicity_59": {k: round(e, 5) for k, e in mirror_symmetry_errors(u, v, 59, mirror=False).items()},
        "errors": {str(s): {k: round(e, 5) for k, e in mirror_symmetry_errors(u, v, s).items()} for s in SHIFTS},
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / "data/cylinder_nektar_wake.mat"))))
