import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_config
from utils.data_loader import build_sim_camera
from utils.graspnet_runner import load_graspnet
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv

from grasp_pipeline.perception import capture_grasp_input
from grasp_pipeline.grasp_predictor import generate_grasps
from grasp_pipeline.ur5_executor import execute_grasp


def main():
    cfg = load_config('sim_ur5.yaml')

    cam_cfg = cfg['camera']
    camera = build_sim_camera(
        cam_cfg['width'],
        cam_cfg['height'],
        cam_cfg['fovy'],
        cam_cfg.get('scale', 1.0),
    )

    net = load_graspnet(cfg['graspnet']['checkpoint'])

    env = UR5GraspEnv()
    env.reset()

    try:
        grasp_rounds = 4

        for _ in range(grasp_rounds):
            for _ in range(500):
                env.step()

            end_points, cloud = capture_grasp_input(env, camera, cfg)
            gg = generate_grasps(net, end_points, cloud, cfg, visual=False)

            if gg is None:
                print('no grasp pose')
                continue

            execute_grasp(env, gg)

    finally:
        env.close()


if __name__ == '__main__':
    main()