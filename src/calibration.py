"""Read the Middlebury Stereo 2014 calibration format."""
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np


@dataclass(frozen=True)
class Calibration:
    K0: np.ndarray
    K1: np.ndarray
    baseline: float | None = None

    def __post_init__(self):
        for matrix in (self.K0, self.K1):
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                    or not np.allclose(matrix[2], [0, 0, 1])
                    or abs(np.linalg.det(matrix)) < 1e-12):
                raise ValueError("Invalid camera intrinsic matrix.")
        if self.baseline is not None and (not np.isfinite(self.baseline) or self.baseline <= 0):
            raise ValueError("Baseline must be positive.")


def read_calibration(path):
    content = Path(path).read_text(encoding="utf-8-sig")

    def read_matrix(key):
        match = re.search(rf"(?m)^\s*{key}\s*=\s*\[([^\]]+)\]", content)
        if not match:
            raise ValueError(f"Missing {key} matrix in calibration file.")
        values = [float(v) for v in re.split(r"[\s;,]+", match.group(1).strip()) if v]
        if len(values) != 9:
            raise ValueError(f"{key} must contain nine values.")
        return np.asarray(values).reshape(3, 3)

    field = re.search(r"(?m)^\s*baseline\s*=\s*([^\s]+)", content)
    return Calibration(read_matrix("cam0"), read_matrix("cam1"),
                       float(field.group(1)) if field else None)
