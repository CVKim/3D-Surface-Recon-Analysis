import os
import cv2
import json
import numpy as np
import open3d as o3d

from datetime import datetime

def compute_pca_transform_python(points,
                                 use_trim=True,
                                 tail_percent=0.05):
    """
    points: (N,3) 또는 (N,5) 가능.
      - (N,5)인 경우 앞의 3개 xyz만 PCA에 사용.
    return:
      T: (4,4) float32
      centroid: (3,) float32
      eigvecs: (3,3) float32  (컬럼이 주성분 벡터)
    """
    P = np.asarray(points, dtype=np.float32)
    if P.ndim != 2 or P.shape[1] < 3:
        raise ValueError(f"points must be (N,>=3). got {P.shape}")

    XYZ = P[:, :3]  # ✅ PCA는 xyz만

    # 유효점만
    m = np.isfinite(XYZ).all(axis=1)
    XYZ = XYZ[m]
    if XYZ.shape[0] < 3:
        raise ValueError("Not enough valid points for PCA")

    # trim(꼬리 제거): x 기준이든 축 기준이든 네가 쓰던 로직 유지하되 xyz만 적용
    if use_trim:
        # 각 축별로 tail_percent 만큼 제거 (간단/안정)
        lo = np.quantile(XYZ, tail_percent, axis=0)
        hi = np.quantile(XYZ, 1.0 - tail_percent, axis=0)
        keep = np.all((XYZ >= lo) & (XYZ <= hi), axis=1)
        XYZ = XYZ[keep]
        if XYZ.shape[0] < 3:
            raise ValueError("Not enough points after trimming for PCA")

    centroid = XYZ.mean(axis=0)

    X0 = XYZ - centroid
    cov = (X0.T @ X0) / max(1, (X0.shape[0] - 1))

    # 공분산은 (3,3)
    eigvals, eigvecs = np.linalg.eigh(cov)  # eigvecs: (3,3)

    # 큰 고유값 순으로 정렬
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order].astype(np.float32)

    # 방향 보정(옵션): 네 C++처럼 두번째/세번째 축 부호 맞추고 오른손 좌표계 유지
    min_pt = XYZ.min(axis=0)
    max_pt = XYZ.max(axis=0)
    direction = (max_pt - min_pt).astype(np.float32)

    # Y축(2nd PC)
    if direction.dot(eigvecs[:, 1]) < 0:
        eigvecs[:, 1] *= -1
    # Z축(3rd PC)
    if direction.dot(eigvecs[:, 2]) < 0:
        eigvecs[:, 2] *= -1

    # 오른손 좌표계: x = y × z
    eigvecs[:, 0] = np.cross(eigvecs[:, 1], eigvecs[:, 2])

    # transform: R^T, t = -R^T c
    R = eigvecs.T  # (3,3)
    t = -R @ centroid

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = t

    return T, centroid.astype(np.float32), eigvecs.astype(np.float32)

def apply_transform(points, T):
    """
    points: (N,3) 또는 (N,5) 이상
    T: (4,4)

    - xyz만 변환한다.
    - 나머지 컬럼(px,py 등)은 그대로 유지한다.
    """
    P = np.asarray(points, dtype=np.float32)
    T = np.asarray(T, dtype=np.float32)

    if P.ndim != 2 or P.shape[1] < 3:
        raise ValueError(f"points must be (N,>=3). got {P.shape}")
    if T.shape != (4, 4):
        raise ValueError(f"T must be (4,4). got {T.shape}")

    XYZ = P[:, :3]  # ✅ PCA 변환 대상은 xyz만
    ones = np.ones((XYZ.shape[0], 1), dtype=np.float32)
    homo = np.concatenate([XYZ, ones], axis=1)  # (N,4)

    # (N,4) @ (4,4)^T -> (N,4)
    transformed_homo = homo @ T.T
    XYZ2 = transformed_homo[:, :3]

    if P.shape[1] == 3:
        return XYZ2

    out = P.copy()
    out[:, :3] = XYZ2
    return out

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def save_png(path: str, img_bgr: np.ndarray):
    ensure_dir(os.path.dirname(path))
    ok = cv2.imwrite(path, img_bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {path}")


def save_ply_points(path: str, points_xyz: np.ndarray, colors_rgb: np.ndarray = None):
    """
    points_xyz: (N,3) float
    colors_rgb: (N,3) float in [0,1] (optional)
    """
    ensure_dir(os.path.dirname(path))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points_xyz, dtype=np.float64))
    if colors_rgb is not None:
        c = np.asarray(colors_rgb, dtype=np.float64)
        if c.max() > 1.0:
            c = c / 255.0
        pcd.colors = o3d.utility.Vector3dVector(c)
    o3d.io.write_point_cloud(path, pcd, write_ascii=False)


def save_text(path: str, s: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)

def save_json(path: str, obj):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def param_dirname(args) -> str:
    # 폴더명이 너무 길어지면 여기서 축약하면 됨
    return (
        f"STRIDE={args.stride}_"
        f"SECS={args.num_sections}_"
        f"PW={args.proj_width}_PH={args.proj_height}_"
        f"WIN={args.window_size}_STEP={args.step}_"
        f"CELL={args.cell_size}_MINKEEP={args.min_keep_size}_"
        f"XY={args.xy_threshold}_DZ={args.dz_threshold}_"
        f"KNN={args.knn}_SIGMA={args.sigma_xy}_"
        f"RG={int(args.use_radius_gate)}_"
        f"MB={int(args.use_median_base)}"
    )

def _fmt_float(x: float) -> str:
    # 0.5 -> "0.5", 1.0 -> "1", 0.050000 -> "0.05"
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def param_dirname(args) -> str:
    """
    디렉토리 예:
    bk_sweep__STRIDE=1_SECS=1_PW=800_PH=50_WIN=15_STEP=3_CELL=0.5_MINKEEP=50
        - key 순서 고정
        - float 표기
    """
    return (
        f"STRIDE={int(args.stride)}_"
        f"SECS={int(args.num_sections)}_"
        f"PW={int(args.proj_width)}_PH={int(args.proj_height)}_"
        f"WIN={int(args.window_size)}_STEP={int(args.step)}_"
        f"CELL={_fmt_float(args.cell_size)}_"
        f"MINKEEP={int(args.min_keep_size)}"
    )

def make_unique_run_dir(base_dir: str) -> str:
    """
    base_dir 아래에 timestamp__runXXXX 형태로 유니크한 폴더를 만든다.
    """
    ensure_dir(base_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    existing = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    run_ids = []
    for d in existing:
        if "__run" in d:
            try:
                rid = int(d.split("__run")[-1])
                run_ids.append(rid)
            except Exception:
                pass
    next_id = (max(run_ids) + 1) if run_ids else 0

    run_dir = os.path.join(base_dir, f"{stamp}__run{next_id:04d}")
    ensure_dir(run_dir)
    return run_dir