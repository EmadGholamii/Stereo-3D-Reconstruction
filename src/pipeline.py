"""Command-line and notebook pipeline for calibrated sparse stereo."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .features import load_images, detect_sift
from .matching import match_features, matched_points
from .calibration import read_calibration
from .epipolar_geometry import estimate_fundamental, sampson_distance, epipoles
from .pose_estimation import essential_matrix, recover_pose
from .triangulation import reconstruct, sample_colors, write_ply
from .visualization import draw_features, draw_matching, draw_epipolar, draw_reprojections, draw_cloud
from .sample import create_sample


def run(data_dir, output_dir, ratio=0.75, ransac_threshold=1.0, max_error=3.0,
        min_parallax=0.1, seed=12, metric_scale=False, nfeatures=0):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(seed)
    cv2.setNumThreads(1)
    im0, im1 = load_images(data_dir/"im0.png", data_dir/"im1.png")
    cal = read_calibration(data_dir/"calib.txt")
    kp0, des0 = detect_sift(im0, nfeatures)
    kp1, des1 = detect_sift(im1, nfeatures)
    raw, good = match_features(des0, des1, ratio)
    pts0, pts1 = matched_points(kp0, kp1, good)
    F, mask = estimate_fundamental(pts0, pts1, ransac_threshold)
    in0, in1 = pts0[mask], pts1[mask]
    E = essential_matrix(F, cal.K0, cal.K1)
    R, t_unit, pose_mask = recover_pose(E, in0, in1, cal.K0, cal.K1)
    p0, p1 = in0[pose_mask], in1[pose_mask]
    if metric_scale and cal.baseline is None:
        raise ValueError("Metric scaling requires a known baseline in millimeters.")
    scale, unit = (cal.baseline, "mm") if metric_scale else (1.0, "baseline units")
    t = t_unit * scale
    xyz, keep, proj0, proj1, err0, err1, parallax = reconstruct(
        p0, p1, cal.K0, cal.K1, R, t, max_error, min_parallax)
    if keep.sum() < 8:
        raise ValueError("Fewer than eight points passed reconstruction quality checks.")
    points, colors = xyz[keep], sample_colors(im0, p0[keep])
    write_ply(output_dir/"point_cloud.ply", points, colors)
    draw_features(im0, im1, kp0, kp1, figure_dir/"01_sift_keypoints.png")
    draw_matching(im0, im1, kp0, kp1, raw, good, [m for m,k in zip(good,mask) if k],
                  figure_dir/"02_feature_matches.png", seed)
    draw_epipolar(im0, im1, in0, in1, F, figure_dir/"03_epipolar_geometry.png", seed)
    draw_reprojections(im0, im1, p0[keep], p1[keep], proj0[keep], proj1[keep],
                       figure_dir/"04_reprojection.png", seed)
    draw_cloud(points, colors, unit, figure_dir/"05_point_cloud.png")
    distance = sampson_distance(F, in0, in1)
    e0, e1 = epipoles(F)
    is_sample = (data_dir/"ground_truth.json").exists()
    metrics = {
        "dataset": "synthetic procedural demo" if is_sample else data_dir.name,
        "seed":seed,"opencv":cv2.__version__,"numpy":np.__version__,
        "parameters":{"lowe_ratio":ratio, "ransac_threshold_px":ransac_threshold,
                      "ransac_confidence":0.99, "max_reprojection_error_per_view_px":max_error,
                      "min_parallax_deg":min_parallax,"nfeatures":nfeatures},
        "keypoints_left":len(kp0),"keypoints_right":len(kp1),
        "initial_matches":len(raw),"ratio_matches":len(good),
        "ransac_inliers":int(mask.sum()),"ransac_outliers":int((~mask).sum()),
        "ransac_inlier_percent":float(mask.mean()*100), "pose_inliers":int(pose_mask.sum()),
        "validated_3d_points":int(keep.sum()), "median_sampson_distance_px":float(np.median(distance)),
        "mean_reprojection_left_px":float(err0[keep].mean()),
        "mean_reprojection_right_px":float(err1[keep].mean()),
        "mean_reprojection_overall_px":float((err0[keep].mean()+err1[keep].mean())/2),
        "median_parallax_deg":float(np.median(parallax[keep])),
        "F":F.tolist(),"E":E.tolist(),"R":R.tolist(),"t_unit":t_unit.tolist(),
        "K0":cal.K0.tolist(),"K1":cal.K1.tolist(),"epipoles_homogeneous":[e0.tolist(),e1.tolist()],
        "baseline_mm":cal.baseline,"translation":t.tolist(),"point_cloud_units":unit,
        "pose_choice":"OpenCV essential decomposition; candidate selected by positive-depth cheirality",
        "scope":"Reprojection statistics computed on final validated points, not historical matches."
    }
    if is_sample:
        truth = json.loads((data_dir/"ground_truth.json").read_text(encoding="utf-8"))
        gtR, gtt = np.array(truth["rotation"]), np.array(truth["translation_m"])
        metrics["synthetic_pose_validation"] = {
            "rotation_error_deg":float(np.degrees(np.arccos(np.clip((np.trace(R@gtR.T)-1)/2,-1,1)))),
            "translation_direction_error_deg":float(np.degrees(np.arccos(np.clip(t_unit @ (gtt/np.linalg.norm(gtt)),-1,1))))
        }
    (output_dir/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="Directory containing im0.png, im1.png and calib.txt")
    source.add_argument("--demo", action="store_true", help="Generate the original synthetic stereo pair")
    parser.add_argument("--output", type=Path, default=Path("results/runs/latest"))
    parser.add_argument("--ratio", type=float, default=.75)
    parser.add_argument("--ransac-threshold", type=float, default=1.)
    parser.add_argument("--max-error", type=float, default=3.)
    parser.add_argument("--min-parallax", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--nfeatures", type=int, default=0, help="SIFT feature cap; zero means unlimited")
    parser.add_argument("--metric-scale", action="store_true", help="Use calibrated baseline in mm")
    args = parser.parse_args()
    data = create_sample(args.output/"synthetic_input", args.seed) if args.demo else args.data_dir
    metrics = run(data, args.output, args.ratio, args.ransac_threshold, args.max_error,
                  args.min_parallax, args.seed, args.metric_scale, args.nfeatures)
    print(json.dumps({k:metrics[k] for k in ("dataset","ransac_inliers","validated_3d_points",
                                            "mean_reprojection_overall_px","point_cloud_units")}, indent=2))


if __name__ == "__main__":
    main()
