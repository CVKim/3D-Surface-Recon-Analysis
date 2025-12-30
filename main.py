import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from distance import cal_distance_python
from dataload import load_mim_depth, depth_to_pointcloud
from visualization import visualize_plane_and_cloud, visualize_distance_cloud
from basetire import create_projection_image_python, reconstruct_from_medians_python, draw_sliding_window_weighted_mean_python, make_plane_python
from utils import ensure_dir, param_dirname, make_unique_run_dir, save_json, save_png, compute_pca_transform_python, apply_transform, save_ply_points

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mim_path", type=str, required=True)

    parser.add_argument("--width", type=int, default=8192)
    parser.add_argument("--height", type=int, default=1940)

    parser.add_argument("--x_offset", type=float, default=0.0)
    parser.add_argument("--y_offset", type=float, default=0.0)
    parser.add_argument("--x_spacing", type=float, default=0.2)
    parser.add_argument("--y_spacing", type=float, default=0.1)
    parser.add_argument("--z_unit", type=float, default=1.0)

    parser.add_argument("--invalid_val", type=float, default=-999.0)

    # sweep params
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--num_sections", type=int, default=2)

    parser.add_argument("--proj_width", type=int, default=1000)
    parser.add_argument("--proj_height", type=int, default=50)

    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--step", type=int, default=5)

    parser.add_argument("--cell_size", type=float, default=1.0)
    parser.add_argument("--min_keep_size", type=int, default=100)

    # distance params (sweep 포함 가능)
    parser.add_argument("--xy_threshold", type=float, default=3.0)
    parser.add_argument("--dz_threshold", type=float, default=0.7)

    # ===== refined distance params (sweep 포함) =====
    parser.add_argument("--knn", type=int, default=16)
    parser.add_argument("--sigma_xy", type=float, default=2.0)
    parser.add_argument("--use_radius_gate", action="store_true")   # 기본 False
    parser.add_argument("--use_median_base", action="store_true")   # 기본 False

    # excluded ranges
    parser.add_argument("--ex1_min", type=int, default=0)
    parser.add_argument("--ex1_max", type=int, default=0)
    parser.add_argument("--ex2_min", type=int, default=1000)
    parser.add_argument("--ex2_max", type=int, default=1000)

    # output
    parser.add_argument("--out_root", type=str, default="./depthXdet_Test")
    parser.add_argument("--run_tag", type=str, default="")
    parser.add_argument("--save_removed", action="store_true")

    # debug/visual
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--show_mpl", action="store_true")
    parser.add_argument("--show_o3d", action="store_true")

    return parser

def main(args: argparse.Namespace) -> int:
    def dprint(*a):
        if args.debug:
            print(*a, flush=True)

    # ============================================================
    #  output dir 구성 (파라미터 폴더 + run 폴더가 계속 늘어나는 구조)
    #   out_root/
    #     <tag__param_dir>/              (하이퍼파라미터로 결정되는 폴더명)
    #       <timestamp__runXXXX>/       (실행할 때마다 계속 누적)
    #         args.json
    #         section_00/...
    # ============================================================

    tag = args.run_tag.strip()
    param_name = param_dirname(args)
    if tag:
        param_name = f"{tag}__{param_name}"

    # 파라미터별 상위 폴더
    param_dir = ensure_dir(os.path.join(args.out_root, param_name))
    # 매 실행마다 계속 늘어나는 run 폴더
    out_dir = make_unique_run_dir(param_dir)

    dprint("[OUT]", out_dir)
    save_json(os.path.join(out_dir, "args.json"), vars(args))

    # -------------------------
    # 1) MIM -> depth
    # -------------------------
    depth = load_mim_depth(
        args.mim_path,
        args.width,
        args.height,
        dtype=np.float32,
        invalid_val=args.invalid_val
    )
    dprint("[INFO] depth:", depth.shape)

    # -------------------------
    # 2) depth -> points (N,5)
    # -------------------------
    points = depth_to_pointcloud(
        depth,
        x_offset=args.x_offset,
        y_offset=args.y_offset,
        x_spacing=args.x_spacing,
        y_spacing=args.y_spacing,
        z_unit=args.z_unit,
        invalid_val=args.invalid_val,
        stride=args.stride
    )
    if points is None or len(points) == 0:
        raise RuntimeError("points empty")

    points_xyz = points[:, :3].astype(np.float32, copy=False)
    dprint("[INFO] points:", points_xyz.shape)

    # -------------------------
    # 3) split sections by X
    # -------------------------
    x_vals = points_xyz[:, 0]
    minX, maxX = float(x_vals.min()), float(x_vals.max())
    sec_w = (maxX - minX) / args.num_sections
    dprint(f"[INFO] X range: {minX:.3f}~{maxX:.3f} sec_w={sec_w:.3f}")

    sections = []
    for s in range(args.num_sections):
        sec_min = minX + sec_w * s
        sec_max = maxX if s == args.num_sections - 1 else (minX + sec_w * (s + 1))
        mask = (x_vals >= sec_min) & (x_vals <= sec_max)
        sec_pts = points_xyz[mask]
        sections.append((sec_min, sec_max, sec_pts))
        dprint(f"[INFO] Section{s}: x=[{sec_min:.3f},{sec_max:.3f}] pts={len(sec_pts)}")

    # -------------------------
    # (선택) mpl figure
    # -------------------------
    if args.show_mpl:
        plt.ion()
        fig, axes = plt.subplots(args.num_sections, 1, figsize=(14, 3 * args.num_sections))
        if args.num_sections == 1:
            axes = [axes]
    else:
        axes = [None] * args.num_sections

    # -------------------------
    # 4) per section pipeline + save
    # -------------------------
    for si, (sec_min, sec_max, sec_points_raw) in enumerate(sections):
        sec_dir = ensure_dir(os.path.join(out_dir, f"section_{si:02d}"))
        dprint("\n" + "="*60)
        dprint(f"[SEC {si}] start | pts={len(sec_points_raw)}")
        dprint("="*60)

        meta = {
            "section_index": si,
            "sec_min": float(sec_min),
            "sec_max": float(sec_max),
            "raw_points": int(len(sec_points_raw)),
        }

        if len(sec_points_raw) < 50:
            dprint(f"[SEC {si}] too few points -> skip")
            save_json(os.path.join(sec_dir, "meta.json"), meta)
            continue

        # ---- (1) PCA ----
        T_sec, centroid_sec, eigvecs = compute_pca_transform_python(
            sec_points_raw,
            use_trim=True,
            tail_percent=0.05
        )
        sec_points_aligned = apply_transform(sec_points_raw, T_sec)[:, :3]
        sec_points_aligned = np.ascontiguousarray(sec_points_aligned.astype(np.float32, copy=False))

        meta["aligned_points"] = int(len(sec_points_aligned))
        save_json(os.path.join(sec_dir, "pca.json"), {
            "T_sec": T_sec.tolist(),
            "centroid": centroid_sec.tolist(),
            "eigvecs_cols": eigvecs.tolist(),
        })
        save_ply_points(os.path.join(sec_dir, "pca_aligned_cloud.ply"), sec_points_aligned)

        # ---- (2) connectivity + projection ----
        proj_img, sec_points_filtered, mapping, removedIdx, removedPts, uMin, uMax, vMin, vMax, filtered2orig = create_projection_image_python(
            sec_points_aligned,
            drop_axis="x",
            width=args.proj_width,
            height=args.proj_height,
            cell_size=args.cell_size,
            min_keep_size=args.min_keep_size,
            build_removed_points_dict=False,
            save_mapping_npy_path=os.path.join(sec_dir, "mapping_arr.npy"),
            use_bincount=True
        )

        meta["filtered_points"] = int(len(sec_points_filtered))
        meta["removed_points"] = int(len(removedIdx))
        meta["uMin_uMax"] = [float(uMin), float(uMax)]
        meta["vMin_vMax"] = [float(vMin), float(vMax)]
        save_png(os.path.join(sec_dir, "projection.png"), proj_img)

        # ---- (3) sliding window weighted mean ----
        vis_img, weighted_pts = draw_sliding_window_weighted_mean_python(
            proj_img,
            window_size=args.window_size,
            step=args.step
        )
        meta["weighted_pts"] = int(0 if weighted_pts is None else len(weighted_pts))
        save_png(os.path.join(sec_dir, "weighted.png"), vis_img)

        if weighted_pts is None or len(weighted_pts) == 0:
            dprint(f"[SEC {si}] weighted_pts empty -> stop")
            save_json(os.path.join(sec_dir, "meta.json"), meta)
            continue

        # ---- (4) base curve ----
        base_curve = reconstruct_from_medians_python(
            weighted_pts,
            img_width=args.proj_width,
            img_height=args.proj_height,
            y_min=uMin, y_max=uMax,
            z_min=vMin, z_max=vMax
        )
        save_ply_points(os.path.join(sec_dir, "base_curve.ply"), base_curve)

        # ---- (5) plane points ----
        plane_points = make_plane_python(
            base_curve,
            aligned_points=sec_points_filtered,
            step=1.0
        )
        meta["plane_points"] = int(len(plane_points))
        save_ply_points(os.path.join(sec_dir, "plane_points.ply"), plane_points)

        if args.show_o3d:
            visualize_plane_and_cloud(sec_points_filtered, plane_points)

        # ---- (6) refined distance cloud ----
        distance_cloud = cal_distance_python(
            plane_points,
            sec_points_filtered,
            y_min=uMin,
            y_max=uMax,
            img_width=args.proj_width,
            ex1_min=args.ex1_min, ex1_max=args.ex1_max,
            ex2_min=args.ex2_min, ex2_max=args.ex2_max,
            xy_threshold=args.xy_threshold,
            dz_threshold=args.dz_threshold,

            # refined params
            knn=args.knn,
            sigma_xy=args.sigma_xy,
            use_radius_gate=bool(args.use_radius_gate),
            use_median_base=bool(args.use_median_base),
        )
        meta["dist_param"] = {
            "knn": int(args.knn),
            "sigma_xy": float(args.sigma_xy),
            "use_radius_gate": bool(args.use_radius_gate),
            "use_median_base": bool(args.use_median_base),
        }

        meta["distance_pts"] = int(0 if distance_cloud is None else len(distance_cloud))

        if distance_cloud is not None and len(distance_cloud) > 0:
            pts = distance_cloud[:, :3].copy()
            colors = (distance_cloud[:, 3:6] / 255.0).clip(0, 1)
            save_ply_points(os.path.join(sec_dir, "distance_cloud.ply"), pts, colors_rgb=colors)

            if args.show_o3d:
                visualize_distance_cloud(distance_cloud)

        save_json(os.path.join(sec_dir, "meta.json"), meta)
        dprint(f"[SEC {si}] saved -> {sec_dir}")

        # mpl 표시(옵션)
        if args.show_mpl and axes[si] is not None:
            axes[si].imshow(vis_img[..., ::-1])
            axes[si].set_title(
                f"Sec{si} Y:[{uMin:.2f},{uMax:.2f}] Z:[{vMin:.2f},{vMax:.2f}] "
                f"filtered={len(sec_points_filtered)} weighted={len(weighted_pts)}"
            )
            axes[si].axis("off")
            plt.pause(0.001)

    if args.show_mpl:
        plt.tight_layout()
        plt.show(block=True)

    return 0


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(main(args))