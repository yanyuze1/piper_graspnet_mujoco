import numpy as np
import spatialmath as sm

from manipulator_grasp.arm.motion_planning import *


def _run_planners(env, robot, action, planner_array, time_array, dt=0.002):
    total_time = np.sum(time_array)
    time_step_num = round(total_time / dt) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)

    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break

            if timei <= time_cumsum[j]:
                planner = planner_array[j - 1]
                value = planner.interpolate(timei - time_cumsum[j - 1])

                if isinstance(value, np.ndarray):
                    joint = value
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(value)
                    joint = robot.get_joint()

                action[:6] = joint
                env.step(action)
                break


def _joint_planner(q_start, q_goal, duration):
    parameter = JointParameter(q_start, q_goal)
    velocity = QuinticVelocityParameter(duration)
    trajectory = TrajectoryParameter(parameter, velocity)
    return TrajectoryPlanner(trajectory)


def _cartesian_planner(T_start, T_goal, duration):
    position = LinePositionParameter(T_start.t, T_goal.t)
    attitude = OneAttitudeParameter(sm.SO3(T_start.R), sm.SO3(T_goal.R))
    cartesian = CartesianParameter(position, attitude)
    velocity = QuinticVelocityParameter(duration)
    trajectory = TrajectoryParameter(cartesian, velocity)
    return TrajectoryPlanner(trajectory)


def execute_grasp(env, gg):
    robot = env.robot

    n_wc = np.array([0.0, -1.0, 0.0])
    o_wc = np.array([-1.0, 0.0, -0.5])
    t_wc = np.array([0.85, 0.8, 1.6])

    T_wc = sm.SE3.Trans(t_wc) * sm.SE3(sm.SO3.TwoVectors(x=n_wc, y=o_wc))
    T_co = sm.SE3.Trans(gg.translations[0]) * sm.SE3(
        sm.SO3.TwoVectors(
            x=gg.rotation_matrices[0][:, 0],
            y=gg.rotation_matrices[0][:, 1],
        )
    )
    T_wo = T_wc * T_co

    action = np.zeros(7)

    q0 = robot.get_joint()

    time1 = 1
    q1 = np.array([0.0, 0.0, np.pi / 2, 0.0, -np.pi / 2, 0.0])
    planner1 = _joint_planner(q0, q1, time1)
    _run_planners(env, robot, action, [planner1], [0.0, time1])

    time2 = 1
    robot.set_joint(q1)
    T1 = robot.get_cartesian()
    T2 = T_wo * sm.SE3(-0.1, 0.0, 0.0)
    planner2 = _cartesian_planner(T1, T2, time2)
    _run_planners(env, robot, action, [planner2], [0.0, time2])

    time3 = 1
    T3 = T_wo
    planner3 = _cartesian_planner(T2, T3, time3)
    _run_planners(env, robot, action, [planner3], [0.0, time3])

    for _ in range(1000):
        action[-1] += 0.2
        action[-1] = np.min([action[-1], 255])
        env.step(action)

    time4 = 1
    T4 = sm.SE3.Trans(0.0, 0.0, 0.3) * T3
    planner4 = _cartesian_planner(T3, T4, time4)

    time5 = 1
    T5 = sm.SE3.Trans(1.4, 0.3, T4.t[2]) * sm.SE3(sm.SO3(T4.R))
    planner5 = _cartesian_planner(T4, T5, time5)

    time6 = 1
    T6 = sm.SE3.Trans(0.0, 0.0, -0.1) * T5
    planner6 = _cartesian_planner(T5, T6, time6)

    _run_planners(
        env,
        robot,
        action,
        [planner4, planner5, planner6],
        [0.0, time4, time5, time6],
    )

    for _ in range(1000):
        action[-1] -= 0.2
        action[-1] = np.max([action[-1], 0])
        env.step(action)

    time7 = 1
    T7 = sm.SE3.Trans(0.0, 0.0, 0.1) * T6
    planner7 = _cartesian_planner(T6, T7, time7)
    _run_planners(env, robot, action, [planner7], [0.0, time7])

    time8 = 1
    q8 = robot.get_joint()
    planner8 = _joint_planner(q8, q0, time8)
    _run_planners(env, robot, action, [planner8], [0.0, time8])