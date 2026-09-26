#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and its affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import magnum as mn
import numpy as np

from habitat.core.logging import HabitatLogger

from habitat.tasks.rearrange.social_nav.orca.orca import orca, Agent

rearrange_logger = HabitatLogger(
    name="rearrange_task",
    level=int(os.environ.get("HABITAT_REARRANGE_LOG", logging.ERROR)),
    format_str="[%(levelname)s,%(name)s] %(asctime)-15s %(filename)s:%(lineno)d %(message)s",
)


def robot_human_vec_dot_product(robot_pos, human_pos, base_T):
    """Compute the dot product between the human_robot vector and robot forward vector"""
    vector_human_robot = human_pos[[0, 2]] - robot_pos[[0, 2]]
    vector_human_robot = vector_human_robot / np.linalg.norm(
        vector_human_robot
    )
    forward_robot = compute_forward_vector(base_T)
    return np.dot(forward_robot, vector_human_robot)


def compute_forward_vector(base_transorm):
    """Compute the forward vector of the agent based on its transformation matrix."""
    forward_vector = np.array(
        base_transorm.transform_vector(mn.Vector3(1, 0, 0))
    )[
        [0, 2]
    ]  # x, z, y
    forward_vector = forward_vector / np.linalg.norm(forward_vector)
    return forward_vector


def compute_forward_vector_3d(base_transorm):
    """Compute the forward vector of the agent based on its transformation matrix."""
    forward_vector = np.array(
        base_transorm.transform_vector(mn.Vector3(1, 0, 0))
    )
    forward_vector = forward_vector / np.linalg.norm(forward_vector)
    return forward_vector


def update_rel_targ_obstacle_orca(
    humanoid_agent_radius,
    current_agent_position,
    new_candidate_pos,
    old_candidate_pos=None,
    tau=10,
    time_step=0.25,
    spot_agent_radius = None,
    agent_direction=None,
):
    """
    Compute arguments for all agents in play and update agent direction using ORCA, with respect to other agents trajectories.

    Args:
        agent_radius: radius of the agent
        current_agent_position: position of the agent
        candidate_pos: new positions of all candidates
        old_candidate_pos: old positions of all candidates
        tau: time horizon for ORCA
        time_step: time step for ORCA
        agent_direction: direction of the agent

    Returns:
        new_velocity_vec: new velocity vector of the agent

    """

    if spot_agent_radius is None:
        spot_agent_radius = humanoid_agent_radius

    agent_velocity = (
        agent_direction / time_step
    )  #  è uguale calcolare la velocità rispetto al target e rispetto alla posizione precedente
    current_agent = Agent(
        position=current_agent_position,
        max_speed=5.0,
        velocity=agent_velocity,
        radius=humanoid_agent_radius,
        pref_velocity=agent_velocity,
    )

    # Create agents for all candidates. If old_candidate_pos is None (e.g. first time step), use zero velocity
    candidates_agents = [
        Agent(
            position=pos,
            max_speed=5.0,
            velocity=(
                np.array([0.0, 0.0])
                if old_candidate_pos is None
                else np.array((pos - old_candidate_pos[i]) / time_step)
            ),
            radius=spot_agent_radius if i == 0 else humanoid_agent_radius,
            pref_velocity=(
                np.array([0.0, 0.0])
                if old_candidate_pos is None
                else np.array((pos - old_candidate_pos[i]) / time_step)
            ),
        )
        for i, pos in enumerate(new_candidate_pos)
    ]

    # Calculate new velocities using ORCA for each agent
    new_velocity_vec = orca(current_agent, candidates_agents, tau, time_step)
    # This HAS to be mapped back to previous time step - also time_step should probably be 0.033 since 1500 steps are 50 seconds of video.
    return (
        new_velocity_vec * time_step
    )  # new_velocity_vec #current_agent_position
