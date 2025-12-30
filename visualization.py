import numpy as np

import open3d as o3d


def visualize_pointcloud_open3d(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Z 기준 컬러링 (보기 좋게)
    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.stack(
        [z_norm, 1.0 - z_norm, np.zeros_like(z_norm)],
        axis=1
    )
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 다운샘플 (선택)
    pcd = pcd.voxel_down_sample(voxel_size=0.3)

    o3d.visualization.draw_geometries(
        [pcd],
        window_name="MIM PointCloud",
        width=1600,
        height=900
    )

def visualize_before_after(points_before, points_after):
    pcd_before = o3d.geometry.PointCloud()
    pcd_after  = o3d.geometry.PointCloud()

    pcd_before.points = o3d.utility.Vector3dVector(points_before)
    pcd_after.points  = o3d.utility.Vector3dVector(points_after)

    # 색상
    pcd_before.paint_uniform_color([1.0, 0.0, 0.0])  # red
    pcd_after.paint_uniform_color([0.0, 1.0, 0.0])   # green

    # 보기 좋게 약간 이동
    pcd_after.translate([0, 0, -np.linalg.norm(points_after[:,2]) * 0.02])

    o3d.visualization.draw_geometries(
        [pcd_before, pcd_after],
        window_name="PCA Alignment (Red=Original, Green=Aligned)",
        width=1600,
        height=900
    )

def visualize_plane_and_cloud(
    aligned_points,
    plane_points
):
    # aligned cloud
    pcd_cloud = o3d.geometry.PointCloud()
    pcd_cloud.points = o3d.utility.Vector3dVector(aligned_points)
    pcd_cloud.paint_uniform_color([0.7, 0.7, 0.7])  # gray

    # base plane
    pcd_plane = o3d.geometry.PointCloud()
    pcd_plane.points = o3d.utility.Vector3dVector(plane_points)
    pcd_plane.paint_uniform_color([1.0, 1.0, 0.0])  # yellow

    o3d.visualization.draw_geometries(
        [pcd_cloud, pcd_plane],
        window_name="Base Plane Reconstruction",
        width=1600,
        height=900
    )

def visualize_distance_cloud(colored_points):
    """
    colored_points: (N,6) -> x,y,dz,r,g,b
    """

    if len(colored_points) == 0:
        print("[WARN] Empty distance cloud")
        return

    pts = colored_points[:, :3].copy()
    colors = colored_points[:, 3:6] / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries(
        [pcd],
        window_name="dz encoded in Z",
        width=1600,
        height=900
    )


