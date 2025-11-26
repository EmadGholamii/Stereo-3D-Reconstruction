# Results

- `historical_metrics.json`: values transcribed from the user's saved notebook output and differing report narrative; no rerun.
- `figures/historical_point_cloud.png`: original user-generated point-cloud visualization, archived for provenance; not a new validated reconstruction.
- `metrics.json`, `point_cloud.ply`, `figures/01_*.png` through `05_*.png`: corrected run on the included synthetic data, using metric scaling. The cloud has 2,221 vertices. No original Middlebury photo is included.

Reproduce the corrected results from the repository root:

```bash
python -m src.pipeline --data-dir data/sample --output results/runs/sample --metric-scale
```

| Figure | Purpose |
| --- | --- |
| 01_sift_keypoints | Keypoint locations and scales in each view |
| 02_feature_matches | Initial, Lowe-filtered and RANSAC-inlier match samples |
| 03_epipolar_geometry | Corresponding epipolar lines and location of epipoles |
| 04_reprojection | Observed and reprojected validated points |
| 05_point_cloud | Validated sparse colored reconstruction |

The original report and notebook used different or inconsistent recorded values. Historical metrics are not comparable to the demo as an accuracy benchmark.
