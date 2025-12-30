import numpy as np
import open3d as o3d

def cal_distance_python(
#     return np.asarray(colored_points, dtype=np.float32)
    base_plane_points,      # (Nb,3)
    aligned_points,         # (Na,3)
    y_min,
    y_max,
    img_width,
    ex1_min, ex1_max,
    ex2_min, ex2_max,
    xy_threshold=3.0,
    dz_threshold=0.3,

    # ===== 정교화 파라미터 =====
    knn=16,                 # KNN 개수 (8~32 추천)
    sigma_xy=2.0,           # 가중치 σ (단위: same as x,y)
    use_radius_gate=True,   # True면 원형 게이트 사용
    use_median_base=False   # True면 base_z를 weighted mean 대신 median 기반으로
):
    """
    return: (N,6) float32 -> [x, y, dz, r, g, b]
    """

    if aligned_points is None or len(aligned_points) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    # 1) y 1%~99% 슬라이스
    y_vals = aligned_points[:, 1].copy()
    y_vals.sort()
    lower_idx = min(int(len(y_vals) * 0.01), len(y_vals) - 1)
    upper_idx = min(int(len(y_vals) * 0.99), len(y_vals) - 1)
    y_lower_thr = y_vals[lower_idx]
    y_upper_thr = y_vals[upper_idx]

    # 2) KD-tree (base plane)
    pcd_base = o3d.geometry.PointCloud()
    pcd_base.points = o3d.utility.Vector3dVector(base_plane_points.astype(np.float64, copy=False))
    kdtree = o3d.geometry.KDTreeFlann(pcd_base)

    colored_points = []

    inv_sigma2 = 1.0 / (2.0 * (sigma_xy ** 2) + 1e-12)

    for pt in aligned_points:
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])

        # y gate
        if y < y_lower_thr or y > y_upper_thr:
            continue

        # KNN search
        # open3d는 query가 float64를 선호
        q = np.array([x, y, z], dtype=np.float64)
        k = int(max(1, knn))
        _, idxs, _ = kdtree.search_knn_vector_3d(q, k)

        if len(idxs) == 0:
            continue

        neigh = base_plane_points[np.asarray(idxs, dtype=np.int32)]
        # neigh: (k,3)
        dx = x - neigh[:, 0]
        dy = y - neigh[:, 1]

        # xy gate (더 안정적인 radius gate 추천)
        if use_radius_gate:
            r2 = dx*dx + dy*dy
            if r2.min() >= (xy_threshold ** 2):
                continue
        else:
            # 기존 방식 유지
            if (np.abs(dx).min() >= xy_threshold) or (np.abs(dy).min() >= xy_threshold):
                continue

        # base_z 추정 (가중 평균 or median)
        if use_median_base:
            # 가까운 것 위주로 (거리 작은 순 정렬 후 상위 일부 median)
            r2 = dx*dx + dy*dy
            order = np.argsort(r2)
            top = order[:max(3, min(len(order), k//2))]
            base_z = float(np.median(neigh[top, 2]))
        else:
            w = np.exp(-(dx*dx + dy*dy) * inv_sigma2).astype(np.float64)
            ws = float(w.sum())
            if ws < 1e-12:
                continue
            base_z = float((w * neigh[:, 2]).sum() / ws)

        dz = z - base_z

        # projection-x
        proj_x = 0
        if y_max > y_min:
            norm_y = (y - y_min) / (y_max - y_min)
            norm_y = float(np.clip(norm_y, 0.0, 1.0))
            proj_x = int(norm_y * (img_width - 1))

        in_excluded = ((ex1_min <= proj_x <= ex1_max) or (ex2_min <= proj_x <= ex2_max))

        # 색상 결정
        if in_excluded:
            r, g, b = 255, 255, 255
        else:
            if dz > dz_threshold:
                r, g, b = 0, 255, 0
            elif dz < -dz_threshold:
                r, g, b = 255, 0, 0
            else:
                r, g, b = 128, 128, 128

        colored_points.append([x, y, dz, r, g, b])

    return np.asarray(colored_points, dtype=np.float32)
