import collections
import numpy as np
from gym import spaces
import os
import csv

from habitat.core.embodied_task import Measure
from habitat.core.registry import registry
from habitat.core.simulator import Sensor, SensorTypes
from habitat.tasks.rearrange.multi_task.pddl_sensors import PddlSubgoalReward
from habitat.tasks.rearrange.utils import (
    UsesArticulatedAgentInterface,
    coll_name_matches,
)
from habitat.tasks.rearrange.social_nav.utils import (
    robot_human_vec_dot_product,
    compute_forward_vector_3d
)


@registry.register_measure
class DidAgentsCollide(Measure):
    """
    Detects if the 2 agents in the scene are colliding with each other at the
    current step. Only supports 2 agent setups.
    """

    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "did_collide"

    def reset_metric(self, *args, **kwargs):
        self.update_metric(
            *args,
            **kwargs,
        )

    # TODO: update this metric to consider all agents in the scene
    def update_metric(self, *args, task, **kwargs):
        sim = task._sim
        sim.perform_discrete_collision_detection()
        contact_points = sim.get_physics_contact_points()
        found_contact = False

        agent_ids = [
            articulated_agent.sim_obj.object_id
            for articulated_agent in sim.agents_mgr.articulated_agents_iter
        ]

        for cp in contact_points:
            if coll_name_matches(cp, agent_ids[0]):
                if any(coll_name_matches(cp, id) for id in agent_ids[1:]):
                    found_contact = True
                    break

        self._metric = found_contact


@registry.register_measure
class DidAgentCollideWithTarget(Measure):
    """
    Detects if the agent collided with its target
    """

    def __init__(self, *args, config, **kwargs):
        self.target_agent_idx = config.target_agent_idx
        super().__init__(*args, **kwargs)

    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "did_collide_with_target"

    def reset_metric(self, *args, **kwargs):
        self.update_metric(
            *args,
            **kwargs,
        )

    # TODO: update this metric to consider all agents in the scene
    def update_metric(self, *args, task, **kwargs):
        sim = task._sim
        sim.perform_discrete_collision_detection()
        contact_points = sim.get_physics_contact_points()
        contact_with_target = False

        agent_ids = [
            articulated_agent.sim_obj.object_id
            for articulated_agent in sim.agents_mgr.articulated_agents_iter
        ]
        target_agent_id = agent_ids[self.target_agent_idx]

        for cp in contact_points:
            if coll_name_matches(cp, agent_ids[0]):
                if coll_name_matches(cp, target_agent_id):
                    contact_with_target = True
                    break

        self._metric = contact_with_target


@registry.register_measure
class NumAgentsCollide(Measure):
    """
    Cumulative number of steps in the episode the agents are in collision.
    """

    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "num_agents_collide"

    def reset_metric(self, *args, task, **kwargs):
        task.measurements.check_measure_dependencies(
            self._get_uuid(), [DidAgentsCollide._get_uuid()]
        )
        self._metric = 0
        self.update_metric(
            *args,
            task=task,
            **kwargs,
        )

    def update_metric(self, *args, task, **kwargs):
        did_collide = task.measurements.measures[
            DidAgentsCollide._get_uuid()
        ].get_metric()
        self._metric += int(did_collide)


@registry.register_measure
class AreAgentsClose(Measure):
    """
    Detects if any of the humanoid agents is close to the robot at the current step.
    The idea behind this measure is to recycle it for the multi-agent setting.
    This metric can be used in both AreCrowdAgentsWithinThreshold, OtherAgentCommunicationWithinThreshold,
    and as the new way to define FoundHuman. e.g. if measure[target_idx] is True, the human has been found.
    """

    def __init__(self, *args, sim, config, **kwargs):
        self._sim = sim
        self._tot_agents = config.tot_agents
        self._contact = [False for _ in range(self._tot_agents[1:])]
        self._x_len = config.x_len
        self._y_len = config.y_len

        super().__init__(*args, **kwargs)

    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "are_agents_close"

    def reset_metric(self, *args, **kwargs):
        self._metric = [False for _ in range(self._tot_agents[1:])]
        self.update_metric(
            *args,
            **kwargs,
        )

    def update_metric(self, *args, task, **kwargs):

        # check robot position
        my_T = self._sim.get_agent_data(
            0
        ).articulated_agent.base_transformation

        # get the position of the other agents
        other_pos = [
            self._sim.get_agent_data(i).articulated_agent.base_pos
            for i in range(1, self._tot_agents)
        ]

        # get the relative position of the other agents
        rel_pos = [my_T.inverted().transform_point(j) for j in other_pos]
        # z coordinate is the height.
        dist = ((rel_pos[0] ** 2) / (self._x_len**2)) + (
            (rel_pos[1] ** 2) / (self._y_len**2)
        )

        # define contact as distance less than 1
        self._metric = [d < 1 for d in dist]
        
        
        

@registry.register_measure
class StepsFollowingWrongAgents(Measure):
    """
    Detects if any of the humanoid agents is close to the robot at the current step.
    The idea behind this measure is to recycle it for the multi-agent setting.
    This metric can be used in both AreCrowdAgentsWithinThreshold, OtherAgentCommunicationWithinThreshold,
    and as the new way to define FoundHuman. e.g. if measure[target_idx] is True, the human has been found.
    """
    def __init__(self, *args, sim, config, **kwargs):
        self._sim = sim
        self._target_agent_idx = config.target_agent_idx
        self._distance_threshold = config.distance_threshold
        # TODO: find active_agents property and remove one, remove also spot
        self._wrong_agents_idx = [i for i in range(1, len(self._sim.agents_mgr.agent_names)) if i != self._target_agent_idx]
        super().__init__(*args, **kwargs)
    
    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "steps_following_wrong_agents"

    def reset_metric(self, *args, **kwargs):
        self._metric = np.zeros(len(self._wrong_agents_idx))
        self.update_metric(
            *args,
            **kwargs,
        )
    
    def update_metric(self, *args, **kwargs):
        """
        Updates the metric based on the current distance between the robot and
        each of the non-target agents. If the distance is less than the threshold,
        the following steps for that one agents are incremented.
        Else, they are reset to 0.
        """

        # check robot position
        robot_pos = self._sim.get_agent_data(
            0
        ).articulated_agent.base_pos

        # Pseudo
        
        other_pos = [self._sim.get_agent_data(
            i
        ).articulated_agent.base_pos for i in self._wrong_agents_idx]
        
        dist = np.array([self._sim.geodesic_distance(robot_pos, p) for p in other_pos])
        
        self._metric[dist < self._distance_threshold] += 1
        #self._metric[dist >= self._distance_threshold] = 0
        
        


@registry.register_measure
class HasTargetBeenSeen(Measure):
    """
    Measure registering whether the target of the multi-agent navigation
    has been seen at least once by the spot agent.
    """
    
    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "has_target_been_seen"
    
    def __init__(self, *args, sim, config, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._metric = False
        self._sim = sim
        self._target_agent_idx = config.target_agent_idx


    def reset_metric(self, *args, **kwargs):
        self._metric = False
        self.update_metric(
            *args,
            **kwargs,
        )
    
    def update_metric(self, *args, **kwargs):
        
        if self._metric is True:
            return 
        
        spot_agent_id = 0
        spot_T = self._sim.get_agent_data(
            spot_agent_id
        ).articulated_agent.sim_obj.transformation
        spot_pos = spot_T.translation

        target_pos = self._sim.get_agent_data(
            self._target_agent_idx
        ).articulated_agent.base_pos

        dist = self._sim.geodesic_distance(target_pos, spot_pos)
        facing_target = (
            robot_human_vec_dot_product(np.array(spot_pos), np.array(target_pos), spot_T) > 0.5
        )

        self._metric = dist < 2 and facing_target
        
@registry.register_measure
class AvgCommunicationInstances(Measure):
    """
    Measure registering the average amount of communication instances happening
    """
    
    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "avg_communication_instances"
    
    def __init__(self, *args, sim, config, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._metric = 0
        self._last_step_comm = False
        self._default_comm = np.zeros((3,), dtype=np.float32)


    def reset_metric(self, *args, **kwargs):
        self._metric = 0
        self.update_metric(
            *args,
            **kwargs,
        )
    
    def update_metric(self, *args, task, **kwargs):
        
        uuid = f"agent_2_other_agent_communication_within_threshold"
        
        comm_instance = task.measurements.measures[
            uuid
        ].get_metric()
        
        if not self._last_step_comm and comm_instance != self._default_comm:
            self._metric += 1
            self._last_step_comm = True
        elif comm_instance == self._default_comm:
            self._last_step_comm = False
        
            
        
        

        
@registry.register_measure
class HaveHumanoidsMet(Measure):
    """
    Measure registering whether the target of the multi-agent navigation
    has been seen at least once by any agent.
    """
    
    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "have_humanoids_met"
    
    def __init__(self, *args, sim, config, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._sim = sim
        self._target_agent_idx = config.target_agent_idx
        self._spot_agent_idx = config.spot_agent_idx
        self._metric = np.array([False for i in range(1, len(sim.agents_mgr.agent_names)) if i != self._target_agent_idx and i != self._spot_agent_idx])
        self._steps_after_seen = np.zeros(self._metric.shape, dtype=int)
        # create a variable self._location_where_seen which will contain coordinates (e.g. np.array([x,y])) and is the dimension of self._metric
        self._location_where_seen = np.zeros((len(self._metric), 3), dtype=float)
        self._direction_when_seen = np.zeros((len(self._metric), 3), dtype=float)
        # 100 should come from config
        self.agent_trajectories = [collections.deque(maxlen=100) for _ in range(len(self._metric))]
        # TODO: do we need displacement?
        #self._seen_displacement = np.zeros(self._metric.shape, dtype=float)


    def reset_metric(self, *args, **kwargs):
        self._metric = np.array([False] * len(self._metric))
        
        self._steps_after_seen = np.zeros(self._metric.shape, dtype=int)
        self._location_where_seen = np.zeros((len(self._metric), 3), dtype=float)
        self._direction_when_seen = np.zeros((len(self._metric), 3), dtype=float)
        for e in self.agent_trajectories:
            e.clear()
            
        self.update_metric(
            *args,
            **kwargs,
        )
    
    def update_metric(self, *args, **kwargs):
        
        agent_ids = [ i for i in range(1, len(self._sim.agents_mgr.agent_names)) if i != self._target_agent_idx and i != self._spot_agent_idx]
        agent_Ts = [self._sim.get_agent_data(i).articulated_agent.sim_obj.transformation for i in agent_ids]
        agent_pos = [t.translation for t in agent_Ts]

        target_pos = self._sim.get_agent_data(
            self._target_agent_idx
        ).articulated_agent.base_pos
        
        target_T = self._sim.get_agent_data(
            self._target_agent_idx
        ).articulated_agent.sim_obj.transformation

        distances = [self._sim.geodesic_distance(target_pos, p) for p in agent_pos]
        facing_target = [
            robot_human_vec_dot_product(np.array(target_pos), np.array(p), t) > 0.5
            for p, t in zip(agent_pos, agent_Ts)
        ]
        
        # Create new_metric: True if the agent sees the target (distance < 2 and facing the target)
        new_metric = np.array([(d < 2 and f) for d, f in zip(distances, facing_target)])

        # Determine if the agent is seeing the target again (currently sees it and has seen it before)
        seen_again = np.logical_and(new_metric, self._metric)

        # If new_metric is true and seen_again is false, increment steps
        # If new_metric is false and self._metric is true, increment steps
        # If seen_again is true, reset steps to 1
        # Otherwise, steps should be 0
        self._steps_after_seen += np.logical_and(new_metric, np.logical_not(seen_again)).astype(int)
        self._steps_after_seen += np.logical_and(np.logical_not(new_metric), self._metric).astype(int)
        self._steps_after_seen = np.where(seen_again, 1, self._steps_after_seen)

        # update the location where the agent has seen the target
        self._location_where_seen[new_metric] = np.array(target_pos)
    
        # Update the metric to indicate whether the agent has seen the target
        self._metric = np.logical_or(new_metric, self._metric)
        
        
        # given target_pos [x,y,z], where z is the rotation of the agent, compute the direction
        target_forward = compute_forward_vector_3d(target_T)
        self._direction_when_seen[new_metric] = target_forward
        
        # Store the trajectory of the agents
        for i,e in enumerate(agent_pos):
            self.agent_trajectories[i].appendleft(np.array(e))
        
        # so now we have:
        # - self._metric: whether the agent has seen the target
        # - self._steps_after_seen: number of steps after the agent has seen the target
        # - self._location_where_seen: location where the target agent has been seen
        # - self._direction_when_seen: direction of the target agent when seen
        # - self.agent_trajectories: trajectory of the agents
    
    def get_agent_metric_position_given_id(self, agent_id):
        """
        Given an agent_id, return the position of the agent in the metric array.
        """
        j = 0
        for i in range(1, len(self._sim.agents_mgr.agent_names)):
            if i != self._target_agent_idx and i != self._spot_agent_idx:
                if i == agent_id:
                    return j
                j+=1
        return None
    
    def get_agent_information_from_metric_position(self, agent_metric_position):
        """
        Given an agent metric position, return the metric, steps after seen, location where seen, direction when seen, and trajectory of the agent.
        """
        
        return [self._metric[agent_metric_position], self._steps_after_seen[agent_metric_position], self._location_where_seen[agent_metric_position], self._direction_when_seen[agent_metric_position], np.array(self.agent_trajectories[agent_metric_position])]
        


# TODO: this should be changed
@registry.register_sensor
class OtherAgentGps(UsesArticulatedAgentInterface, Sensor):
    """
    Returns the GPS coordinates of the other agent.
    """

    def __init__(self, sim, config, *args, **kwargs):
        self._sim = sim
        super().__init__(config=config)

    def _get_uuid(self, *args, **kwargs):
        return "other_agent_gps"

    def _get_sensor_type(self, *args, **kwargs):
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args, config, **kwargs):
        return spaces.Box(shape=(2,), low=0, high=1, dtype=np.float32)

    # TODO: change this completely
    def get_observation(self, observations, episode, *args, **kwargs):
        # NOTE: nobody cares about poor 2 :(
        other_agent_id = 1 if self.agent_id == 0 else 0
        my_pos = self._sim.get_agent_data(
            self.agent_id
        ).articulated_agent.base_pos
        other_pos = self._sim.get_agent_data(
            other_agent_id
        ).articulated_agent.base_pos
        return np.array(my_pos - other_pos)[[0, 2]]

    # def get_observation(self, observations, episode, *args, **kwargs):
    #     assert (
    #         self.agent_id < 2
    #     ), f"OtherAgentGps only supports 2 agents, got {self.agent_id=}"
    #     other_agent_id = (self.agent_id + 1) % 2
    #     my_pos = self._sim.get_agent_data(
    #         self.agent_id
    #     ).articulated_agent.base_pos
    #     other_pos = self._sim.get_agent_data(
    #         other_agent_id
    #     ).articulated_agent.base_pos
    #     return np.array(my_pos - other_pos)[[0, 2]]


@registry.register_sensor
class MultiAgentGlobalPredicatesSensor(UsesArticulatedAgentInterface, Sensor):
    """
    Returns the predicates ONLY for the agent this sensor is configured for.
    This is different from `GlobalPredicatesSensor` which returns the
    predicates for all agents.
    """

    def __init__(self, sim, config, *args, task, **kwargs):
        self._task = task
        self._sim = sim
        self._predicates_list = None
        super().__init__(config=config)

    def _get_uuid(self, *args, **kwargs):
        return "multi_agent_all_predicates"

    def _get_sensor_type(self, *args, **kwargs):
        return SensorTypes.TENSOR

    @property
    def predicates_list(self):
        if self._predicates_list is None:
            self._predicates_list = (
                self._task.pddl_problem.get_possible_predicates()
            )
        return self._predicates_list

    def _get_observation_space(self, *args, config, **kwargs):
        return spaces.Box(
            shape=(len(self.predicates_list),), low=0, high=1, dtype=np.float32
        )

    def get_observation(self, observations, episode, *args, **kwargs):
        sim_info = self._task.pddl_problem.sim_info
        truth_values = [p.is_true(sim_info) for p in self.predicates_list]
        return np.array(truth_values, dtype=np.float32)


@registry.register_sensor
class AreCrowdAgentsWithinThreshold(Sensor):
    """
    Returns if the agents are close to each other and about to collide, thus
    the agents should replan.
    """

    def __init__(self, sim, config, *args, **kwargs):
        self._sim = sim
        self._x_len = config.x_len
        self._y_len = config.y_len

        self._should_check = self._x_len > -1.0 and self._y_len > -1.0
        if not self._should_check:
            assert self._x_len <= -1.0 or self._y_len <= -1.0
        self._agent_idx = config.agent_idx
        self._tot_agents = config.tot_agents

        super().__init__(config=config)

    def _get_uuid(self, *args, **kwargs):
        return f"agent_{self._agent_idx}_crowd_agents_within_threshold"

    def _get_sensor_type(self, *args, **kwargs):
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args, config, **kwargs):
        return spaces.Box(shape=(1,), low=0, high=1, dtype=np.float32)

    def get_observation(self, observations, episode, *args, **kwargs):
        if not self._should_check:
            return np.array([0.0], dtype=np.float32)

        other_agent_ids = [
            i for i in range(self._tot_agents) if i != self._agent_idx
        ]

        my_T = self._sim.get_agent_data(
            self._agent_idx
        ).articulated_agent.base_transformation

        other_pos = [
            self._sim.get_agent_data(i).articulated_agent.base_pos
            for i in other_agent_ids
        ]

        rel_pos = [my_T.inverted().transform_point(j) for j in other_pos]

        # z coordinate is the height.
        dist = [
            ((rel_i[0] ** 2) / (self._x_len**2))
            + ((rel_i[1] ** 2) / (self._y_len**2))
            for rel_i in rel_pos
        ]

        return np.array([any([d < 1 for d in dist])], dtype=np.float32)


# TODO: change this to multiagents
@registry.register_sensor
class AreAgentsWithinThreshold(Sensor):
    """
    Returns if the agents are close to each other and about to collide, thus
    the agents should replan.
    """

    def __init__(self, sim, config, *args, **kwargs):
        self._sim = sim
        self._x_len = config.x_len
        self._y_len = config.y_len

        self._should_check = self._x_len > -1.0 and self._y_len > -1.0
        if not self._should_check:
            assert self._x_len <= -1.0 or self._y_len <= -1.0
        self._agent_idx = config.agent_idx

        super().__init__(config=config)

    def _get_uuid(self, *args, **kwargs):
        return f"agent_{self._agent_idx}_agents_within_threshold"

    def _get_sensor_type(self, *args, **kwargs):
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args, config, **kwargs):
        return spaces.Box(shape=(1,), low=0, high=1, dtype=np.float32)

    def get_observation(self, observations, episode, *args, **kwargs):
        if not self._should_check:
            return np.array([0.0], dtype=np.float32)

        other_agent_id = (self._agent_idx + 1) % 2
        my_T = self._sim.get_agent_data(
            self._agent_idx
        ).articulated_agent.base_transformation

        other_pos = self._sim.get_agent_data(
            other_agent_id
        ).articulated_agent.base_pos
        rel_pos = my_T.inverted().transform_point(other_pos)
        # NOTE: this differs from the obj_sensors distance
        # z coordinate is the height.
        dist = ((rel_pos[0] ** 2) / (self._x_len**2)) + (
            (rel_pos[1] ** 2) / (self._y_len**2)
        )
        return np.array([dist < 1], dtype=np.float32)


class CommunicationConfig:
        
    SIMPLE = 'simple'
    COMPLEX = 'complex'
    COMPLETE = 'complete'
    NONE = 'None'
    
    @staticmethod
    def valid_values():
        return {CommunicationConfig.SIMPLE, CommunicationConfig.COMPLEX, CommunicationConfig.COMPLETE, CommunicationConfig.NONE}

@registry.register_sensor
class OtherAgentCommunicationWithinThreshold(Sensor):
    """
    Returns different signals if the spot agent is close to a human, if the signal is 1, then the agent is close to the target human, if the agent is -1, then the agent is close to the other human, if the agent is 0, then the agent is not close to any human.
    If agent is close in terms of geodesic distance, registers the encounter.

    Returns:
    - 1 if the agent is the target agent
    - -1 if the agent is the other agent
    - 0 if the agent is not close to any human
    """

    def __init__(self, sim, task, config, *args, **kwargs):
        self._sim = sim
        self._task = task
        # self._x_len = config.x_len
        # self._y_len = config.y_len

        assert config.agent_idx != 0, "This sensor is only for humanoid agents"
        # assert config.agent_idx != config.target_agent_idx, "This sensor is only for other agents"
        # self._should_check = self._x_len > -1.0 and self._y_len > -1.0
        # if not self._should_check:
        #     assert self._x_len <= -1.0 or self._y_len <= -1.0

        self._agent_idx = config.agent_idx
        self._target_agent_idx = config.target_agent_idx
        self._is_target = self._agent_idx == self._target_agent_idx
        
        assert(config.communication_complexity in CommunicationConfig.valid_values())       
        self._communication_complexity = config.communication_complexity
        self._register_communication = config.register_communication
        self._use_default_tokens = config.use_default_tokens
        
        self._metric_position = self._get_agent_metric_position(sim)
                
        super().__init__(config=config)

    def _get_uuid(self, *args, **kwargs):
        return f"agent_{self._agent_idx}_other_agent_communication_within_threshold"

    def _get_generic_uuid(*args, **kwargs):
        return "other_agent_communication_within_threshold"
    
    def _get_sensor_type(self, *args, **kwargs):
        return SensorTypes.TENSOR

    def _get_observation_space(self, *args, **kwargs):
        # TODO-VALE: set here the observation space for the different communication complexities
        return spaces.Box(shape=(3,), low=0, high=1, dtype=np.float32)

    def _get_agent_metric_position(self, sim):
        j = 0
        for i in range(1, len(sim.agents_mgr.agent_names)):
            if i != 0 and i != self._target_agent_idx:
                if i == self._agent_idx:
                    return j
                    
                j +=1
    
    def _get_cardinal_direction(self, phi):
        '''
        Given the angle phi, normalize it between 0 and 2*pi and return the cardinal direction formed by the angle.
        
        Cardinal direction are as follows:
            - 1 - North
            - 2 - North-East
            - 3 - East
            - 4 - South-East
            - 5 - South
            - 6 - South-West
            - 7 - West
            - 8 - North-West
        '''
        # Normalize angle to be within 0 to 2*pi
        phi_norm = phi % (2 * np.pi)

        # Determine the direction class
        direction_class = int((8 * phi_norm) / (2 * np.pi)) + 1

        # Handle wrap-around case for North
        if direction_class == 9:
            direction_class = 1

        return direction_class
    
    def _map_direction_to_instruction(self, direction_class):
        '''
        Given a direction class, this method maps it to a textual instruction. Direction classes are as follows:
            - 1 - North
            - 2 - North-East
            - 3 - East
            - 4 - South-East
            - 5 - South
            - 6 - South-West
            - 7 - West
            - 8 - North-West
        '''
        instruction_map = {
            1: 'You should head North',
            2: 'You should head North-East',
            3: 'You should head East',
            4: 'You should head South-East',
            5: 'You should head South',
            6: 'You should head South-West',
            7: 'You should head West',
            8: 'You should head North-West'
        }
        return instruction_map.get(direction_class, "Invalid direction class")
    
    def get_observation(self, *args, **kwargs):
        # if not self._should_check:
        #     return np.array([0.0], dtype=np.float32)
        
        if self._is_target:
            # TODO-PINLAB: Think about this
            return np.array([1], dtype=np.float32)
        
        other_agent_id = 0
        
        other_T = self._sim.get_agent_data(
            other_agent_id
        ).articulated_agent.sim_obj.transformation
        other_pos = other_T.translation
        
        my_pos = self._sim.get_agent_data(
            self._agent_idx
        ).articulated_agent.base_pos
        
        my_T = self._sim.get_agent_data(
            self._agent_idx
        ).articulated_agent.sim_obj.transformation

        dist = self._sim.geodesic_distance(other_pos, my_pos)
        facing_me = (
            robot_human_vec_dot_product(np.array(other_pos), np.array(my_pos), other_T) > 0.5
        )

        if (dist < 2 and facing_me):
            
            
            if self._communication_complexity == CommunicationConfig.SIMPLE:
                return np.array([1] if self._is_target else [-1], dtype=np.float32)
            
            elif self._communication_complexity == CommunicationConfig.COMPLEX:
                
                
                # Should this only work if the current agent has seen the target agent before?
                has_been_seen = self._task.measurements.measures[
                    HaveHumanoidsMet._get_uuid()
                ].get_metric()
                
                has_curr_agent_seen_target = has_been_seen[self._metric_position] # FIX THIS
                
                if not has_curr_agent_seen_target:
                    return np.array([-1], dtype=np.float32)
                sensor_uuid = f"agent_{other_agent_id}_goal_to_agent_gps_compass"
                # find goal from the other agent point of view
                sensor_data = self._task.sensor_suite.sensors[
                    sensor_uuid
                ].get_observation(self._task)
                
                # use phi to determine the cardinal direction
                phi = sensor_data[1]
                
                
                return np.array([self._get_cardinal_direction(phi)], dtype=np.float32)
            
            elif self._communication_complexity == CommunicationConfig.COMPLETE:
                
                # Should this only work if the current agent has seen the target agent before?
                has_been_seen = self._task.measurements.measures[
                    HaveHumanoidsMet._get_uuid()
                ].get_metric()
                
                has_curr_agent_seen_target = has_been_seen[self._metric_position]
                
                communication_data = self._task.measurements.measures[
                    HaveHumanoidsMet._get_uuid()
                ].get_agent_information_from_metric_position(self._metric_position)
                
                if communication_data[0]:
                    ego_distance = self._sim.geodesic_distance(my_pos, communication_data[2])
                    ego_location = my_T.inverted().transform_point(communication_data[2])
                    communication_data[2] = np.array(ego_location)
                    communication_data[3] = np.array(my_T.transform_vector(communication_data[3]))
                    
                ego_traj = np.array(communication_data[4])
                for i,el in enumerate(ego_traj) :
                    ego_traj[i] = np.array(my_T.inverted().transform_point(el))
                communication_data[4] = ego_traj
                        
                
                if self._register_communication :
                    base_folder = "communication_data"
                    if not os.path.exists(base_folder):
                        os.makedirs(base_folder)  # Create the folder if it doesn't exist
                    # Define the path to your CSV file 
                    csv_file_path = os.path.join(base_folder, f"{self._sim.ep_info.episode_id}.csv")
                    
                    # Extract individual components from communication_data
                    has_seen_target = communication_data[0]
                    steps_ago = communication_data[1]
                    where_seen = communication_data[2]  # np.array with shape (2,)
                    target_direction = communication_data[3]  # np.array with shape (3,)
                    agent_trajectory = communication_data[4]  # list of np.array with shape (2,)
                    
                    true_target_location = np.array(self._sim.get_agent_data(
                        self._target_agent_idx
                    ).articulated_agent.base_pos)
                    
                    ego_true_target_location = np.array(my_T.inverted().transform_point(np.array(true_target_location)))
                    
                    # Convert np.arrays to lists for CSV writing
                    where_seen = where_seen.tolist()
                    target_direction = target_direction.tolist()
                    agent_trajectory = [point.tolist() for point in agent_trajectory]
                    ego_true_target_location = ego_true_target_location.tolist()
                    
                    # Check if the file exists
                    file_exists = os.path.isfile(csv_file_path)
                    
                    # Open the CSV file in append mode (will create the file if it doesn't exist)
                    with open(csv_file_path, mode='a', newline='') as csv_file:
                        csv_writer = csv.writer(csv_file)
                        
                        # Write the header if the file didn't exist before
                        if not file_exists:
                            csv_writer.writerow([
                                "has_seen_target",  # Header for the boolean flag
                                "steps_ago",        # Header for the integer
                                "where_seen",         # Header for the x,y point
                                "target_direction",       # Header for the x,y,z vector
                                "agent_trajectory",        # Header for the trajectory list
                                "gt_target_location"
                            ])
                        
                        # Write the data row
                        csv_writer.writerow([
                            has_seen_target,  # Boolean flag
                            steps_ago,        # Integer
                            where_seen,         # List [x, y]
                            target_direction,       # List [x, y, z]
                            agent_trajectory,       # List of Lists [[x1, y1], [x2, y2], ..., [x100, y100]]
                            ego_true_target_location
                        ])
                
                return communication_data
            

        # TODO-VALE: condition return
        # return np.array([0,0,0], dtype=np.float32)
        observation_space_shape = self._get_observation_space().shape
        if self._use_default_tokens:
            if self._communication_complexity == CommunicationConfig.SIMPLE:
                return DEFAULT_TOKENS["simple"]
            elif self._communication_complexity == CommunicationConfig.COMPLEX:
                return DEFAULT_TOKENS["complex"]
            elif self._communication_complexity == CommunicationConfig.COMPLETE:
                return DEFAULT_TOKENS["complete"]
            elif self._communication_complexity == CommunicationConfig.NONE:
                return DEFAULT_TOKENS["complete"]
        
        return np.zeros(observation_space_shape, dtype=np.float32)

DEFAULT_TOKENS = {
    "simple": np.array([0]),
    "complex": np.array([0]),
    "complete": np.array([1000, 1000, 1000])
}

@registry.register_measure
class RearrangeCooperateReward(PddlSubgoalReward):
    """
    `PddlSubgoalReward` adapted for 2 agent setups to penalize and
    potentially end the episode on agent collisions.
    """

    @staticmethod
    def _get_uuid(*args, **kwargs):
        return "rearrange_cooperate_reward"

    def __init__(self, *args, config, **kwargs):
        super().__init__(*args, config=config, **kwargs)
        self._end_on_collide = config.end_on_collide
        self._collide_penalty = config.collide_penalty

    def reset_metric(self, *args, task, **kwargs):
        task.measurements.check_measure_dependencies(
            self._get_uuid(), [DidAgentsCollide._get_uuid()]
        )
        super().reset_metric(*args, task=task, **kwargs)

    def update_metric(self, *args, task, **kwargs):
        super().update_metric(*args, task=task, **kwargs)
        did_collide = task.measurements.measures[
            DidAgentsCollide._get_uuid()
        ].get_metric()

        if did_collide and self._end_on_collide:
            task.should_end = True
            self._metric -= self._collide_penalty
