import os
import cv2
import time
import traceback
import numpy as np

from datetime import datetime

from clustering import _grid_union_find_largest_cluster

def make_projection_image_python(
    points,          # (N,3)
    drop_axis='x',    # 'x', 'y', 'z'
    img_width=1000,
    img_height=100,
):
    assert points.shape[1] == 3

    # ---- 1) projection (u,v) ----
    if drop_axis == 'x':
        u = points[:, 1]   # y
        v = points[:, 2]   # z
    elif drop_axis == 'y':
        u = points[:, 0]   # x
        v = points[:, 2]   # z
    else:
        u = points[:, 0]   # x
        v = points[:, 1]   # y

    uMin, uMax = u.min(), u.max()
    vMin, vMax = v.min(), v.max()

    # 안정성
    if abs(uMax - uMin) < 1e-6 or abs(vMax - vMin) < 1e-6:
        return np.zeros((img_height, img_width, 3), dtype=np.uint8), \
               uMin, uMax, vMin, vMax

    # ---- 2) density accumulation ----
    density = np.zeros((img_height, img_width), dtype=np.float32)

    norm_u = (u - uMin) / (uMax - uMin)
    norm_v = (v - vMin) / (vMax - vMin)

    px = (norm_u * (img_width  - 1)).astype(np.int32)
    py = ((1.0 - norm_v) * (img_height - 1)).astype(np.int32)

    valid = (
        (px >= 0) & (px < img_width) &
        (py >= 0) & (py < img_height)
    )

    for x, y in zip(px[valid], py[valid]):
        density[y, x] += 1.0

    # ---- 3) normalize + colormap ----
    density_norm = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX)
    density_u8 = density_norm.astype(np.uint8)

    color_map = cv2.applyColorMap(density_u8, cv2.COLORMAP_JET)

    return color_map, uMin, uMax, vMin, vMax

def create_projection_image_python(
    points,               # (N,3) aligned cloud in numpy
    drop_axis,            # 'x','y','z'
    width,
    height,
    cell_size=1.0,
    min_keep_size=100,
    base_color=(255,255,255),
    colormap=cv2.COLORMAP_JET,
    log_path="projection_debug.log",   # ★ 로그 파일
    log_prefix="[PROJ]",               # ★ 로그 prefix

    # =========================
    # 안정화 옵션 (기본은 기존 기능 유지)
    # =========================
    build_removed_points_dict=False,   # 기본 False 추천(메모리 폭탄). True면 기존처럼 dict 구성
    removed_points_max=200_000,        # build_removed_points_dict=True라도 너무 크면 제한
    build_mapping_dict=True,           # mapping dict는 "기능 유지" 위해 기본 True
    mapping_dict_max=5_000_000,        # mapping이 너무 크면 dict 대신 "chunk 저장+부분 dict"로 degrade 가능(아래 참고)
    allow_mapping_degrade=False,       # 기본 False: 기능 100% 유지. True면 초대형일 때 안전모드로 degrade
    save_mapping_npy_path=None,        # 예: "sec_dir/mapping_arr.npy" 저장 (orig,u,v) int32
    use_bincount=True                 # density 누적을 np.add.at 대신 bincount로 (더 빠르고 안정적)
):
    """
    안정화 포인트
      (A) removed_points_original dict 생성은 기본 OFF (필요할 때만)
      (B) mapping은 dict 유지하되, 내부적으로는 먼저 (orig,u,v) 배열 생성 → 옵션으로 npy 저장 가능
      (C) density 누적은 bincount로 대체 가능
    """

    # -------------------------
    # 로깅 유틸
    # -------------------------
    def _log(msg):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        line = f"{ts} {log_prefix} {msg}"
        print(line, flush=True)
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            pass

    t0_all = time.perf_counter()
    _log("ENTER create_projection_image_python")

    try:
        # -------------------------
        # 0) 입력 체크
        # -------------------------
        if points is None or len(points) == 0:
            _log("EMPTY input -> return zero image")
            proj = np.zeros((height, width, 3), dtype=np.uint8)
            return proj, np.zeros((0,3),np.float32), {}, [], {}, 0,0,0,0, np.zeros((0,),np.int32)

        _log(f"input raw: type={type(points)}")

        # ★ (N,5) 들어오는 경우 방지: 앞 3개만 사용
        t0 = time.perf_counter()
        points = np.asarray(points, dtype=np.float32)
        _log(f"asarray done in {(time.perf_counter()-t0)*1000:.1f} ms | shape={points.shape} dtype={points.dtype}")

        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"points must be (N,>=3), got {points.shape}")

        t0 = time.perf_counter()
        points_xyz = np.ascontiguousarray(points[:, :3], dtype=np.float32)
        _log(f"points_xyz contiguous in {(time.perf_counter()-t0)*1000:.1f} ms | "
             f"shape={points_xyz.shape} C_CONTIG={points_xyz.flags['C_CONTIGUOUS']}")

        N = int(points_xyz.shape[0])
        original_indices = np.arange(N, dtype=np.int32)
        _log(f"N={N} | width={width} height={height} cell={cell_size} min_keep={min_keep_size}")

        # -------------------------
        # 1) Grid-based Fast Clustering
        # -------------------------
        _log("STEP1 clustering: start (_grid_union_find_largest_cluster)")
        t0 = time.perf_counter()
        keep_mask = _grid_union_find_largest_cluster(
            points_xyz, cell_size=cell_size, min_keep_size=min_keep_size
        )
        _log(f"STEP1 clustering: returned in {(time.perf_counter()-t0):.3f} s | "
             f"type={type(keep_mask)} len={len(keep_mask) if keep_mask is not None else None}")

        t0 = time.perf_counter()
        keep_mask = np.asarray(keep_mask, dtype=bool)
        _log(f"STEP1 clustering: np.asarray(bool) in {(time.perf_counter()-t0)*1000:.1f} ms | "
             f"shape={keep_mask.shape} true={int(keep_mask.sum())} false={int((~keep_mask).sum())}")

        if keep_mask.shape[0] != N:
            raise ValueError(f"keep_mask length mismatch: {keep_mask.shape[0]} vs N={N}")

        t0 = time.perf_counter()
        filtered_points = points_xyz[keep_mask]
        filtered_to_original = original_indices[keep_mask]
        _log(f"STEP1 clustering: indexing in {(time.perf_counter()-t0)*1000:.1f} ms | "
             f"filtered_points={filtered_points.shape}")

        removed_mask = ~keep_mask
        removed_indices = original_indices[removed_mask].tolist()
        _log(f"removed_indices list len={len(removed_indices)}")

        # 안정화: removed_points_original dict는 기본 OFF
        removed_points_original = {}
        if build_removed_points_dict:
            _log("building removed_points_original dict: start")
            t0 = time.perf_counter()

            # 너무 크면 제한
            if len(removed_indices) > removed_points_max:
                _log(f"[WARN] removed_indices={len(removed_indices)} > removed_points_max={removed_points_max} "
                     f"-> only saving first {removed_points_max}")
                use_removed = removed_indices[:removed_points_max]
            else:
                use_removed = removed_indices

            removed_points_original = {int(idx): points_xyz[idx].copy() for idx in use_removed}
            _log(f"building removed_points_original dict: done in {(time.perf_counter()-t0):.3f} s | "
                 f"dict_size={len(removed_points_original)}")
        else:
            _log("building removed_points_original dict: SKIP (build_removed_points_dict=False)")

        # ★ 필터 결과가 비면 여기서 안전 반환
        if filtered_points.shape[0] == 0:
            _log("filtered_points empty -> return zero image")
            proj = np.zeros((height, width, 3), dtype=np.uint8)
            return proj, filtered_points, {}, removed_indices, removed_points_original, 0,0,0,0, filtered_to_original

        # -------------------------
        # 2) 투영 범위 계산
        # -------------------------
        _log("STEP2 range compute: start")
        da = drop_axis.lower()
        if da == 'x':
            u = filtered_points[:, 1]  # y
            v = filtered_points[:, 2]  # z
        elif da == 'y':
            u = filtered_points[:, 0]  # x
            v = filtered_points[:, 2]  # z
        elif da == 'z':
            u = filtered_points[:, 0]  # x
            v = filtered_points[:, 1]  # y
        else:
            raise ValueError(f"Invalid drop_axis: {drop_axis}")

        uMin, uMax = float(u.min()), float(u.max())
        vMin, vMax = float(v.min()), float(v.max())
        _log(f"uMin/uMax={uMin:.6f}/{uMax:.6f}  vMin/vMax={vMin:.6f}/{vMax:.6f}")

        eps = 1e-6
        du = uMax - uMin
        dv = vMax - vMin
        _log(f"du={du:.6f} dv={dv:.6f}")

        if du < eps or dv < eps:
            _log("du/dv too small -> return zero image")
            proj = np.zeros((height, width, 3), dtype=np.uint8)
            return proj, filtered_points, {}, removed_indices, removed_points_original, uMin,uMax,vMin,vMax, filtered_to_original

        # -------------------------
        # 3) density 이미지 생성
        # -------------------------
        _log("STEP3 density: allocate")
        t0 = time.perf_counter()
        density = np.zeros((height, width), dtype=np.float32)
        _log(f"density alloc in {(time.perf_counter()-t0)*1000:.1f} ms | shape={density.shape}")

        _log("STEP3 density: normalize coords")
        t0 = time.perf_counter()
        uNorm = (u - uMin) / du
        vNorm = (v - vMin) / dv
        px = (uNorm * (width - 1)).astype(np.int32)
        py = ((1.0 - vNorm) * (height - 1)).astype(np.int32)
        _log(f"coords norm+quantize in {(time.perf_counter()-t0)*1000:.1f} ms | "
             f"px range=[{int(px.min())},{int(px.max())}] py range=[{int(py.min())},{int(py.max())}]")

        _log("STEP3 density: valid mask")
        t0 = time.perf_counter()
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        nvalid = int(valid.sum())
        _log(f"valid mask in {(time.perf_counter()-t0)*1000:.1f} ms | valid={nvalid}/{len(px)}")

        pxv = px[valid]
        pyv = py[valid]

        if use_bincount:
            _log("STEP3 density: bincount start")
            t0 = time.perf_counter()
            # flat index
            flat = pyv.astype(np.int64) * int(width) + pxv.astype(np.int64)
            counts = np.bincount(flat, minlength=int(width) * int(height)).astype(np.float32, copy=False)
            density[:, :] = counts.reshape((height, width))
            _log(f"STEP3 density: bincount done in {(time.perf_counter()-t0):.3f} s | density.max={float(density.max())}")
        else:
            _log("STEP3 density: np.add.at start")
            t0 = time.perf_counter()
            np.add.at(density, (pyv, pxv), 1.0)
            _log(f"STEP3 density: np.add.at done in {(time.perf_counter()-t0):.3f} s | density.max={float(density.max())}")

        # -------------------------
        # 4) OpenCV normalize + colormap
        # -------------------------
        _log("STEP4 cv2.normalize start")
        t0 = time.perf_counter()
        density_norm = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX)
        _log(f"STEP4 cv2.normalize done in {(time.perf_counter()-t0):.3f} s | "
             f"shape={density_norm.shape} dtype={density_norm.dtype}")

        t0 = time.perf_counter()
        density_u8 = np.ascontiguousarray(density_norm.astype(np.uint8))
        _log(f"STEP4 density_u8 astype+contig in {(time.perf_counter()-t0)*1000:.1f} ms | "
             f"C_CONTIG={density_u8.flags['C_CONTIGUOUS']}")

        _log("STEP4 cv2.applyColorMap start")
        t0 = time.perf_counter()
        proj_img = cv2.applyColorMap(density_u8, colormap)
        _log(f"STEP4 cv2.applyColorMap done in {(time.perf_counter()-t0):.3f} s | "
             f"proj_img shape={proj_img.shape} dtype={proj_img.dtype}")

        # -------------------------
        # 5) pointIdxToPixel 매핑 생성 (기능 유지: dict 반환)
        # -------------------------
        _log("STEP5 mapping start")
        t0 = time.perf_counter()

        # u,v는 filtered_points 기준
        pixelU = np.clip((uNorm * (width - 1)).astype(np.int32), 0, width - 1)
        pixelV = np.clip(((1.0 - vNorm) * (height - 1)).astype(np.int32), 0, height - 1)

        # (orig,u,v) 압축 배열 (나중에 검증/저장용)
        mapping_arr = np.empty((filtered_points.shape[0], 3), dtype=np.int32)
        mapping_arr[:, 0] = filtered_to_original.astype(np.int32, copy=False)
        mapping_arr[:, 1] = pixelU
        mapping_arr[:, 2] = pixelV

        if save_mapping_npy_path:
            try:
                os.makedirs(os.path.dirname(save_mapping_npy_path), exist_ok=True)
                np.save(save_mapping_npy_path, mapping_arr)
                _log(f"STEP5 mapping_arr saved: {save_mapping_npy_path} shape={mapping_arr.shape}")
            except Exception as se:
                _log(f"[WARN] failed to save mapping_arr.npy: {repr(se)}")

        # dict는 “기능 유지” 위해 기본 생성
        if build_mapping_dict:
            msize = int(mapping_arr.shape[0])

            # 너무 크면 안전모드(옵션)
            if (msize > mapping_dict_max) and allow_mapping_degrade:
                _log(f"[WARN] mapping_size={msize} > mapping_dict_max={mapping_dict_max} "
                     f"-> degrade enabled: building partial dict only (first {mapping_dict_max})")
                use_n = int(mapping_dict_max)
                mapping = {int(mapping_arr[i, 0]): (int(mapping_arr[i, 1]), int(mapping_arr[i, 2])) for i in range(use_n)}
            else:
                # 기능 100% 유지: 전체 dict 생성
                # dict pre-size는 파이썬에서 직접 제어 불가하지만, comprehension이 loop보다 조금 더 빠름
                mapping = {int(o): (int(u_), int(v_)) for o, u_, v_ in mapping_arr}

            _log(f"STEP5 mapping dict done | mapping_size={len(mapping)}")
        else:
            mapping = {}
            _log("STEP5 mapping dict SKIP (build_mapping_dict=False)")

        _log(f"STEP5 mapping total done in {(time.perf_counter()-t0):.3f} s")

        _log(f"EXIT OK total={(time.perf_counter()-t0_all):.3f} s")
        return proj_img, filtered_points, mapping, removed_indices, removed_points_original, uMin,uMax,vMin,vMax, filtered_to_original

    except Exception as e:
        _log("EXCEPTION raised inside create_projection_image_python !!!")
        _log("Exception: " + repr(e))
        _log(traceback.format_exc())
        raise

def draw_sliding_window_weighted_mean_python(
    img_YZ,
    window_size,
    step
):
    """
    img_YZ: np.ndarray
        - grayscale (H,W) or BGR (H,W,3)
    window_size: int
    step: int

    return:
        vis_img: BGR image with points drawn
        weighted_points: list of (x,y)
    """

    weighted_points = []

    # --- vis image 준비 ---
    if len(img_YZ.shape) == 2:
        vis = cv2.cvtColor(img_YZ, cv2.COLOR_GRAY2BGR)
    else:
        vis = img_YZ.copy()

    H, W = img_YZ.shape[:2]
    thr = 0

    for x in range(0, W - window_size + 1, step):
        ws = 0.0
        wt = 0.0

        for cx in range(x, x + window_size):
            for y in range(H):
                if img_YZ.ndim == 2:
                    I = img_YZ[y, cx]
                else:
                    # (G + R) * 0.5
                    I = 0.5 * (
                        float(img_YZ[y, cx, 1]) +
                        float(img_YZ[y, cx, 2])
                    )

                if I > thr:
                    ws += y * I
                    wt += I

        if wt > 1e-3:
            my = int(round(ws / wt))
            cx_mid = x + window_size // 2

            weighted_points.append((cx_mid, my))

            # yellow point (BGR)
            cv2.circle(vis, (cx_mid, my), 3, (0, 255, 255), -1)

    return vis, weighted_points

def reconstruct_from_medians_python(
    medians,          # list of (px, py)
    img_width,
    img_height,
    y_min, y_max,
    z_min, z_max
):
    """
    return: (N,3) numpy array, base curve at x=0
    """
    points = []

    for (px, py) in medians:
        Y = (px / (img_width - 1)) * (y_max - y_min) + y_min
        Z = (1.0 - py / (img_height - 1)) * (z_max - z_min) + z_min
        X = 0.0

        points.append([X, Y, Z])

    return np.asarray(points, dtype=np.float32)

def make_plane_python(
    base_points,      # (N,3) numpy array (x=0)
    aligned_points,   # (M,3) numpy array
    step=1.0
):
    """
    return: (K,3) numpy array (plane)
    """
    xmin = aligned_points[:, 0].min()
    xmax = aligned_points[:, 0].max()

    xs = np.arange(xmin, xmax + step, step, dtype=np.float32)

    plane_points = []

    for xo in xs:
        pts = base_points.copy()
        pts[:, 0] = xo
        plane_points.append(pts)

    plane = np.vstack(plane_points)
    return plane
