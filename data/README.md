# Input data

## Synthetic test scene

The included `sample/` directory contains a deterministic procedural stereo pair, calibration, and ground-truth relative camera pose. It is original to this repository and is **not** a Middlebury scene or a replacement for evaluating the original assignment. It consists of textured targets at multiple depths. Recreate it with `python -m src.pipeline --demo --output results/runs/demo --metric-scale`.

## Middlebury Stereo 2014

The assignment specified the [official dataset](https://vision.middlebury.edu/stereo/data/scenes2014/). Download a permitted stereo scene and place its files locally as follows:

```text
data/middlebury/scene/
  im0.png
  im1.png
  calib.txt
```

The dataset provides rectified stereo images and calibration. The pipeline requires both `cam0` and `cam1`, each a 3x3 matrix in bracket/semicolon format. It optionally reads `baseline` (mm). For example, the synthetic sample contains a complete calibration file. Do not copy the synthetic calibration onto real images. If you have resized images, their intrinsics must be adjusted consistently.

Ground-truth disparity files, if available for a particular scene, are not used in this implementation. The exact images and calibration from the historical run were not supplied, and the earlier report and notebook disagree on some quantities. The report shows a motorcycle scene, but the exact source variant and resolution remain unverified.

Local Middlebury data and generated runs are excluded by .gitignore. Check the dataset's use and redistribution terms before publishing source images.
