import numpy as np

def load_mim_depth(
    mim_path,
    width,
    height,
    dtype=np.float32,
    invalid_val=None
):
    raw = np.fromfile(mim_path, dtype=dtype)

    expected = width * height
    extra = raw.size - expected
    print(f"[INFO] raw.size={raw.size}, expected={expected}, extra={extra}")

    if extra < 0:
        raise ValueError("File smaller than expected. Wrong width/height or dtype.")

    # header 제거 (앞부분에 있다고 가정)
    if extra > 0:
        raw = raw[extra:]

    depth = raw.reshape((height, width))

    if invalid_val is not None:
        depth = depth.astype(np.float32)
        depth[depth == invalid_val] = np.nan

    return depth

def depth_to_pointcloud(depth,
                           x_offset, y_offset,
                           x_spacing, y_spacing,
                           z_unit,
                           invalid_val=-999,
                           stride=1,
                           valid_width=None):
    """
    return: (N, 5) float32 -> [X, Y, Z, px, py]
    px,py는 원본 depth 이미지 픽셀 좌표 (j,i)
    valid_width: 8120 같은 "유효 폭"만 쓰고 싶으면 지정
    """
    H, W = depth.shape
    if valid_width is None:
        valid_width = W

    pts = []
    for py in range(0, H, stride):
        row = depth[py]
        for px in range(0, min(valid_width, W), stride):
            z = row[px]
            if (z == invalid_val) or (not np.isfinite(z)):
                continue
            X = x_offset + px * x_spacing
            Y = y_offset + py * y_spacing
            Z = z * z_unit
            pts.append((X, Y, Z, px, py))
    return np.asarray(pts, dtype=np.float32)
