import numpy as np
import open3d as o3d
import torch

from utils.path_setup import setup_graspnet_path

setup_graspnet_path()

from graspnetAPI import GraspGroup  # noqa: E402
from graspnet import pred_decode  # noqa: E402
from collision_detector import ModelFreeCollisionDetector  # noqa: E402


def generate_grasps(net, end_points, cloud, cfg, visual=False):
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)

    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())

    grasp_cfg = cfg['graspnet']
    collision_thresh = grasp_cfg.get('collision_thresh', 0.01)

    if collision_thresh > 0:
        voxel_size = grasp_cfg.get('voxel_size', 0.01)
        detector = ModelFreeCollisionDetector(
            np.asarray(cloud.points),
            voxel_size=voxel_size,
        )
        collision_mask = detector.detect(
            gg,
            approach_dist=0.05,
            collision_thresh=collision_thresh,
        )
        gg = gg[~collision_mask]

    gg.nms().sort_by_score()

    all_grasps = list(gg)
    if len(all_grasps) == 0:
        return None

    vertical = np.array([0, 0, 1])
    angle_threshold = np.deg2rad(30)

    filtered = []
    for grasp in all_grasps:
        approach_dir = grasp.rotation_matrix[:, 0]
        cos_angle = np.dot(approach_dir, vertical)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)

        if angle < angle_threshold:
            filtered.append(grasp)

    if len(filtered) == 0:
        print('[Warning] No vertical grasp found. Using all predictions.')
        filtered = all_grasps
    else:
        print(
            f'Filtered {len(filtered)} grasps within +/-30 deg '
            f'out of {len(all_grasps)} predictions.'
        )

    filtered.sort(key=lambda g: g.score, reverse=True)

    best_grasp = filtered[0]

    result = GraspGroup()
    result.add(best_grasp)

    if visual:
        grippers = result.to_open3d_geometry_list()
        o3d.visualization.draw_geometries([cloud, *grippers])

    return result