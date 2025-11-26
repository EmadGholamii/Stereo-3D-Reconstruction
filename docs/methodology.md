# Methodology

## Coordinate conventions and stages

Let x0 and x1 denote homogeneous pixel coordinates in the left and right cameras. The camera convention is X1 = R X0 + t, with the first camera at the world origin.

1. **SIFT** identifies scale-space extrema and represents local image structure using a 128-dimensional descriptor. Use grayscale images for descriptor generation; keep the original color images for plots and coloring 3D points.
2. **Correspondences**: L2 brute-force KNN with k=2, keeping a match if d1 < 0.75 d2. RANSAC finds a robust fundamental matrix and labels the candidate matches. The returned inlier set is retained for every subsequent step.
3. **Fundamental matrix**: x1^T F x0 = 0. The normalized eight-point algorithm translates and scales the input points to mean radius sqrt(2), solves the linear homogeneous system with SVD, forces the smallest singular value to zero, denormalizes F and normalizes its Frobenius norm. Raw algebraic residuals depend on matrix scale; this project reports median square-root Sampson distance in pixels as an approximate geometric residual on the original RANSAC inliers. The epipoles are null vectors of F and F^T. A finite epipole may lie outside the image; a point at infinity is reported explicitly.
4. **Essential matrix and relative pose**: E = K1^T F K0. Enforce equal first two singular values and a zero third singular value. Normalize the two sets of image points using their own intrinsics. Essential decomposition produces two rotations and two translation signs; OpenCV's recoverPose selects a combination by cheirality. Its returned mask is applied, rather than treating all original matches as valid.
5. **Triangulation**: P0 = K0[I|0], P1 = K1[R|t]. OpenCV's linear triangulation solves the homogeneous system. Reject near-zero homogeneous denominator, non-finite points, nonpositive depth in either camera, low parallax (<0.1 degrees by default), or reprojection error above 3 pixels in either view. The mean reported error is the average of both views over the same surviving points. No bundle adjustment is applied.
6. **Point cloud**: sample left-image RGB values at accepted keypoints, export ASCII PLY, and plot the retained points. By default ||t||=1, so cloud coordinates are expressed in baseline units. If the true baseline in mm is supplied and `--metric-scale` requested, multiply the translation by that baseline before triangulation. Baseline scaling is not a guarantee of absolute reconstruction accuracy.

## Historical findings

The supplied notebook used a single camera matrix (cam0), computed E = K^T F K, ignored the RANSAC mask for pose recovery and triangulated all 4,056 Lowe-filtered matches. It also ignored the recoverPose mask and filtered extremes only for display. The recorded mean error 4.0729 px consequently does not describe the corrected validated subset. Reported values of the original report disagree with the saved notebook output (e.g. 2,342 ratio matches and 2,341 inliers in narrative versus 4,056 and 3,200 in the notebook; focal length approx. 5,299 px versus 3,997.684 px). The matching screenshot in the report itself shows 4,056. Keep these records as separate sources, not as evidence of one verified run.

The missing original stereo files prevent establishing which run was used in the report, rerunning the original experiment or verifying that cam0 and cam1 were identical. The archived original notebook retains its source code and textual outputs; image outputs containing Middlebury material are omitted. The historical point-cloud illustration is not regenerated or presented as corrected results.

## Synthetic validation and limitations

The procedural example projects textured cards at varying depths through two cameras with known, deliberately unequal intrinsics and a slightly rotated second view. It enables repeatable end-to-end testing even without the original dataset. Low reprojection error in this controlled sample does not establish real-world depth accuracy. The point clouds are sparse, and no dense depth, ground-truth disparity comparison, or bundle adjustment is performed. Real calibration uncertainty, occlusions, rolling shutter, repeated textures, low parallax and degenerate camera motion can degrade reconstruction. RANSAC results can vary across OpenCV builds.

## References

- Middlebury Stereo 2014: https://vision.middlebury.edu/stereo/data/scenes2014/
- D. G. Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV, 2004.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- M. A. Fischler and R. C. Bolles, *Random Sample Consensus*, Communications of the ACM, 1981.
- OpenCV documentation: https://docs.opencv.org/4.x/
