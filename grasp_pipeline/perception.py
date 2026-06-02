import cv2

from grasp_pipeline.cv_process import segment_image
from utils.data_loader import get_and_process_data


def capture_grasp_input(env, camera, cfg):
    imgs = env.render()

    color = imgs['img']
    depth = imgs['depth']

    color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    mask = segment_image(color)

    end_points, cloud = get_and_process_data(
        color,
        depth,
        mask,
        camera,
        cfg['graspnet']['num_points'],
        cfg['graspnet'].get('depth_trunc', 2.0),
    )

    return end_points, cloud