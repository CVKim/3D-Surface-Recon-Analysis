
import os, time
import numpy as np
from datetime import datetime

def _grid_union_find_largest_cluster(points_xyz, cell_size=1.0, min_keep_size=100,
                                    log_path="projection_debug.log", log_prefix="[CLUST]"):
    """
    points_xyz: (N,3) float32
    return: keep_mask (N,) bool  (largest connected component in voxel grid)

    ✅ 포인트 union-find(=N) 금지
    ✅ voxel cell(=M) union-find로 변경 (M << N)
    """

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

    t_all = time.perf_counter()
    P = np.asarray(points_xyz, dtype=np.float32)
    N = P.shape[0]
    if N == 0:
        return np.zeros((0,), dtype=bool)

    _log(f"ENTER cell-clustering | N={N} cell_size={cell_size}")

    # 1) voxel index
    t0 = time.perf_counter()
    mins = P.min(axis=0)
    # (N,3) int32 voxel coords
    ijk = np.floor((P - mins) / float(cell_size)).astype(np.int32)
    ix, iy, iz = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    _log(f"voxelize done in {(time.perf_counter()-t0):.3f}s | "
         f"ix:[{ix.min()},{ix.max()}] iy:[{iy.min()},{iy.max()}] iz:[{iz.min()},{iz.max()}]")

    # 2) pack to 1D key (no negative, mins already subtracted)
    t0 = time.perf_counter()
    sx = int(ix.max()) + 1
    sy = int(iy.max()) + 1
    # key = ix + iy*sx + iz*(sx*sy)
    key = ix.astype(np.int64) + iy.astype(np.int64) * sx + iz.astype(np.int64) * (sx * sy)
    _log(f"pack key done in {(time.perf_counter()-t0):.3f}s | sx={sx} sy={sy}")

    # 3) unique cells and mapping point->cell_id
    t0 = time.perf_counter()
    cell_keys, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    M = cell_keys.shape[0]
    _log(f"unique cells done in {(time.perf_counter()-t0):.3f}s | M={M} (cells)")

    # 만약 셀이 너무 작으면(연결성 의미 없을 정도) keep all
    if N < min_keep_size:
        _log(f"N < min_keep_size -> keep all")
        return np.ones((N,), dtype=bool)

    # 4) cell union-find
    parent = np.arange(M, dtype=np.int32)
    size_pts = counts.astype(np.int32)  # each cell's point count

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra = find(a); rb = find(b)
        if ra == rb:
            return
        # union by size (point counts)
        if size_pts[ra] < size_pts[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size_pts[ra] += size_pts[rb]

    # 5) neighbor connectivity on cells (18-neighborhood; 너가 쓰던 neighbor set 유지)
    # delta key = dx + dy*sx + dz*(sx*sy)
    neighbors = [
        (-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1),
        (-1,-1,0),(-1,1,0),(1,-1,0),(1,1,0),
        (-1,0,-1),(-1,0,1),(1,0,-1),(1,0,1),
        (0,-1,-1),(0,-1,1),(0,1,-1),(0,1,1)
    ]
    deltas = np.array([dx + dy*sx + dz*(sx*sy) for dx,dy,dz in neighbors], dtype=np.int64)

    t0 = time.perf_counter()
    # key -> cell_id dict (M개면 충분히 감당됨)
    key2cid = {int(k): i for i, k in enumerate(cell_keys.tolist())}
    _log(f"build dict done in {(time.perf_counter()-t0):.3f}s")

    # union across neighbor cells
    t0 = time.perf_counter()
    # cell_keys는 정렬되어 있고, M 기준 loop는 가능
    for cid, k in enumerate(cell_keys):
        kk = int(k)
        # neighbor check (dict lookup)
        for d in deltas:
            nk = kk + int(d)
            nb = key2cid.get(nk, None)
            if nb is not None:
                union(cid, nb)
    _log(f"neighbor union done in {(time.perf_counter()-t0):.3f}s")

    # 6) find largest component by accumulated point counts
    t0 = time.perf_counter()
    # compress roots
    roots = np.array([find(i) for i in range(M)], dtype=np.int32)
    # sizes already aggregated in size_pts[root]
    # largest root = argmax(size_pts[root]) but roots repeat -> use unique roots
    uniq_roots = np.unique(roots)
    largest_root = uniq_roots[np.argmax(size_pts[uniq_roots])]
    largest_size = int(size_pts[largest_root])
    _log(f"largest component: root={int(largest_root)} pts={largest_size} (min_keep_size={min_keep_size}) "
         f"in {(time.perf_counter()-t0):.3f}s")

    if largest_size < min_keep_size:
        _log("largest_size < min_keep_size -> keep all (C++ behavior equivalent)")
        return np.ones((N,), dtype=bool)

    # 7) keep points whose cell's root == largest_root
    t0 = time.perf_counter()
    cell_root_for_point = roots[inv]  # (N,)
    keep_mask = (cell_root_for_point == largest_root)
    _log(f"make keep_mask done in {(time.perf_counter()-t0):.3f}s | keep={int(keep_mask.sum())}/{N}")
    _log(f"EXIT total={(time.perf_counter()-t_all):.3f}s")
    return keep_mask
