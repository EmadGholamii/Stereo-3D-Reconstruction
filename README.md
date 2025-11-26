# Stereo 3D Reconstruction

Sparse calibrated two-view geometry and 3D reconstruction using SIFT, Lowe's ratio test, RANSAC, a normalized eight-point fundamental matrix, essential matrix decomposition and linear triangulation.

Originally developed as a university 3D Computer Vision exercise; this repository reorganizes the original work as a reproducible Python project and corrects its geometric filtering. It is an academic implementation, not a dense stereo or production 3D-scanning system.

![Synthetic stereo matching: initial, Lowe-filtered, and RANSAC-filtered correspondences](results/figures/02_feature_matches.png)

## Pipeline

1. Load a stereo pair and both camera intrinsic matrices.
2. Extract SIFT features and match descriptors with L2 KNN (Lowe ratio 0.75).
3. Estimate F with RANSAC (1 px, 99% confidence) and refit with the normalized eight-point method.
4. Calculate and constrain E, recover rotation and unit translation using inliers and cheirality.
5. Triangulate only surviving correspondences; reject invalid depths, low parallax and excessive reprojection errors.
6. Export a colored PLY point cloud, matrices, metrics and diagnostic figures.

## Quick start

Python 3.12 was used for local validation. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --data-dir data/sample --output results/runs/sample --metric-scale
python -m pytest -q
```

Generate the synthetic input pair yourself:

```bash
python -m src.pipeline --demo --output results/runs/demo --metric-scale
```

Open the walkthrough with `jupyter notebook notebooks/stereo_reconstruction.ipynb`.

## Results

The following two result sets are deliberately separate. Original images and calibration were not attached, so the historical run cannot yet be rerun and has not been claimed as independently verified.

| Metric | Historical notebook output | Corrected synthetic demo |
| --- | ---: | ---: |
| Left SIFT keypoints | 11,761 | 3,707 |
| Right SIFT keypoints | 11,928 | 3,456 |
| Initial matches | 11,761 | 3,707 |
| Lowe ratio matches | 4,056 | 2,423 |
| RANSAC inliers | 3,200 | 2,224 |
| RANSAC inlier percentage | 78.90% | 91.79% |
| Validated 3D points | Not recorded | 2,221 |
| Mean reprojection error (px) | 4.0729 (all ratio matches) | 0.0496 (validated points) |

These runs use different input data and selection rules; their numbers are **not a benchmark or direct accuracy comparison**. The synthetic scene has known geometry, and the recovered rotation and translation-direction errors were approximately 0.011 and 0.282 degrees respectively. Original numerical values from the notebook and inconsistent report values are in [historical_metrics.json](results/historical_metrics.json).

![Corrected synthetic 3D point cloud](results/figures/05_point_cloud.png)

See [all result files](results/README.md) for the diagnostic plots, matrices and PLY file.

## Use Middlebury data

Obtain a stereo scene from the [Middlebury Stereo 2014 dataset](https://vision.middlebury.edu/stereo/data/scenes2014/). The original report illustrates a red motorcycle scene. The exact acquisition is not confirmed without the original images and calibration. Follow the [data instructions](data/README.md) and run:

```bash
python -m src.pipeline --data-dir data/middlebury/scene --output results/runs/middlebury
```

Add `--metric-scale` only when the file contains the known positive baseline in millimeters. The default reconstruction has arbitrary scale (one baseline unit); metric scaling does not remove other estimation errors. Both camera matrices must correspond to the pixel coordinates of the supplied images.

## Repository

| Path | Contents |
| --- | --- |
| `src/` | Modular feature detection, matching, calibration, epipolar geometry, pose, reconstruction and visualization |
| `notebooks/` | Executable walkthrough and archived original code |
| `data/` | Dataset instructions and an original synthetic stereo sample |
| `results/` | Historical recorded metrics and corrected demo outputs |
| `docs/` | Methodology, limitations, and references |
| `tests/` | Geometry and pipeline validation |

## Method and limitations

See [methodology](docs/methodology.md) for camera conventions, mathematical steps and discrepancies found in the original submission. The model assumes pinhole/rectified images with known intrinsics and negligible residual distortion. Sparse feature matching may fail with low texture, repeated patterns, occlusion, planar degeneracy, or extremely small camera baseline. The point cloud is sparse and contains only validated correspondences.

**Data attribution:** Middlebury images are external dataset material. They are intentionally not redistributed in this repository; follow the source terms before publishing data or derived visualizations. The included sample and updated plots are generated procedurally. The original university assignment and personal student identifiers are excluded.
