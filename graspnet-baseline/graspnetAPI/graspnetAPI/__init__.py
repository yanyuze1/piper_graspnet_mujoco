__author__ = 'mhgou'
__version__ = '1.2.11'

from .grasp import Grasp, GraspGroup, RectGrasp, RectGraspGroup

try:
    from .graspnet import GraspNet
except Exception:
    GraspNet = None

GraspNetEval = None