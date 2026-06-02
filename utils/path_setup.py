import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def setup_graspnet_path():
    graspnet_root = os.path.join(_ROOT, 'graspnet-baseline')

    _add_path(os.path.join(graspnet_root, 'graspnetAPI'))
    _add_path(os.path.join(graspnet_root, 'models'))
    _add_path(os.path.join(graspnet_root, 'dataset'))
    _add_path(os.path.join(graspnet_root, 'utils'))
    _add_path(os.path.join(graspnet_root, 'pointnet2'))
    _add_path(os.path.join(graspnet_root, 'knn'))
    _add_path(os.path.join(_ROOT, 'manipulator_grasp'))