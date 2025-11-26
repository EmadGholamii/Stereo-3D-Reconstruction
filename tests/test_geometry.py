"""Regression tests for the modular calibrated stereo pipeline."""
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.calibration import read_calibration
from src.epipolar_geometry import eight_point, epipoles, sampson_distance
from src.pose_estimation import essential_matrix, recover_pose
from src.triangulation import project, projection_matrices, reconstruct, write_ply
from src.visualization import clip_line
from src.pipeline import run


ROOT = Path(__file__).resolve().parents[1]


def geometry():
    rng = np.random.default_rng(42)
    K0 = np.array([[800.,0,320],[0,790,240],[0,0,1]])
    K1 = np.array([[850.,0,330],[0,820,245],[0,0,1]])
    R, _ = cv2.Rodrigues(np.array([.01,.04,-.003]))
    t = np.array([-.98,.1,.05])
    t /= np.linalg.norm(t)
    X = rng.uniform([-2,-1,5],[2,1,16],size=(50,3))
    P0,P1=projection_matrices(K0,K1,R,t)
    return K0,K1,R,t,X,project(X,P0),project(X,P1)


def test_calibration_reads_both_cameras():
    calibration=read_calibration(ROOT/'data/sample/calib.txt')
    assert not np.array_equal(calibration.K0, calibration.K1)
    assert calibration.baseline > 0


def test_calibration_rejects_missing_cam1(tmp_path):
    p=tmp_path/'calib.txt'
    p.write_text('cam0=[800 0 320; 0 800 240; 0 0 1]')
    with pytest.raises(ValueError,match='cam1'):
        read_calibration(p)


def test_normalized_eight_point_and_epipoles():
    _,_,_,_,_,p,q = geometry()
    F=eight_point(p,q)
    assert np.linalg.matrix_rank(F,tol=1e-10)==2
    assert np.max(sampson_distance(F,p,q)) < 1e-6
    e0,e1=epipoles(F)
    assert np.linalg.norm(F@e0)<1e-10
    assert np.linalg.norm(F.T@e1)<1e-10
    assert np.allclose(sampson_distance(F,p,q),sampson_distance(F*10,p,q),atol=1e-9)


def test_eight_point_exact_minimum():
    *_,p,q=geometry()
    F=eight_point(p[:8],q[:8])
    assert np.max(sampson_distance(F,p[:8],q[:8]))<1e-6


def test_pose_with_unequal_intrinsics():
    K0,K1,R,t,_,p,q=geometry()
    E=essential_matrix(eight_point(p,q),K0,K1)
    s=np.linalg.svd(E,compute_uv=False)
    assert np.isclose(s[0],s[1]) and s[2]<1e-8
    Rh,th,mask=recover_pose(E,p,q,K0,K1)
    assert mask.all()
    assert np.allclose(Rh,R,atol=1e-6)
    assert np.allclose(th,t,atol=1e-6)


def test_triangulation_and_negative_depth():
    K0,K1,R,t,X,p,q=geometry()
    X=np.vstack([X, [0.2,0.1,-5.]])
    P0,P1=projection_matrices(K0,K1,R,t)
    recovered,mask,*_=reconstruct(project(X,P0),project(X,P1),K0,K1,R,t)
    assert mask[:-1].all() and not mask[-1]
    assert np.allclose(recovered[:-1],X[:-1],atol=1e-6)


def test_line_clipping_vertical_and_horizontal():
    assert clip_line([1,0,-12],50,40)==[(12,0),(12,39)]
    assert clip_line([0,1,-7],50,40)==[(0,7),(49,7)]
    assert clip_line([1,0,100],50,40) is None


def test_ply_export(tmp_path):
    target=tmp_path/'cloud.ply'
    write_ply(target,np.array([[1.,2.,3.],[4.,5.,6.]]),np.array([[255,0,0],[0,255,0]]))
    text=target.read_text()
    assert 'element vertex 2' in text
    assert '1 2 3 255 0 0' in text


def test_synthetic_end_to_end(tmp_path):
    results=run(ROOT/'data/sample',tmp_path,metric_scale=True)
    assert results['ransac_inliers'] <= results['ratio_matches']
    assert 500 < results['validated_3d_points'] <= results['pose_inliers'] <= results['ransac_inliers']
    assert results['mean_reprojection_overall_px']<.5
    assert results['synthetic_pose_validation']['rotation_error_deg']<1.
    assert results['synthetic_pose_validation']['translation_direction_error_deg']<3.
    assert len(list((tmp_path/'figures').glob('*.png')))==5
    assert (tmp_path/'metrics.json').exists()
    assert f"element vertex {results['validated_3d_points']}" in (tmp_path/'point_cloud.ply').read_text()
