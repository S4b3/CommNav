"""Isolate the real policy computations from Habitat-Sim import side effects.

Only class/function definitions are compiled from the checked-out sources.
Sensor UUIDs, registration, and timing are replaced below; the ResNet, LSTM,
action distribution, policy forward methods, and weights are real. This tests
tensor compatibility, not simulator observations or environment integration.
"""

import abc
import ast
import importlib.util
import logging
import math
import sys
import typing
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gym.spaces as spaces
import numpy as np
import torch
from omegaconf import OmegaConf
from torch import Size, Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
HB = ROOT / "habitat-baselines/habitat_baselines"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def definitions(path, namespace, names):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(tree, str(path), "exec"), namespace)


def trainer_communication_methods():
    """Execute the trainer's actual COMM methods without constructing a simulator."""
    path = HB / "rl/ppo/ppo_trainer.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PPOTrainer")
    names = {"process_communication", "_process_numeric_communication", "_process_text_communication", "_normalize_communication_info"}
    cls.bases = []
    cls.decorator_list = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    tree.body = [cls]
    ns = {"np": np, "torch": torch, "F": F, "logger": logging.getLogger(__name__)}
    exec(compile(tree, str(path), "exec"), ns)
    return ns["PPOTrainer"]()


def make_policy(monkeypatch, has_communication=True):
    tensor_dict = load_file("release_tensor_dict", HB / "common/tensor_dict.py")
    monkeypatch.setitem(sys.modules, "habitat_baselines.common.tensor_dict", tensor_dict)
    rnn = load_file("release_rnn", HB / "rl/models/rnn_state_encoder.py")
    resnet = load_file("release_resnet", HB / "rl/ddppo/policy/resnet.py")
    running = load_file("release_running", HB / "rl/ddppo/policy/running_mean_and_var.py")
    ns = dict(vars(typing), **globals())
    ns.update(
        baseline_registry=SimpleNamespace(register_policy=lambda cls: cls),
        g_timer=SimpleNamespace(avg_time=lambda *a, **kw: lambda fn: fn),
        build_rnn_state_encoder=rnn.build_rnn_state_encoder,
        resnet=resnet,
        RunningMeanAndVar=running.RunningMeanAndVar,
        get_num_actions=lambda space: space.shape[0],
    )
    for name, uuid in {
        "ImageGoalSensor": "imagegoal",
        "IntegratedPointGoalGPSAndCompassSensor": "pointgoal_with_gps_compass",
        "PointGoalSensor": "pointgoal",
        "ObjectGoalSensor": "objectgoal",
        "EpisodicGPSSensor": "gps",
        "HeadingSensor": "heading",
        "ProximitySensor": "proximity",
        "EpisodicCompassSensor": "compass",
        "InstanceImageGoalSensor": "instance_imagegoal",
    }.items():
        ns[name] = type(name, (), {"cls_uuid": uuid})
    ns["OtherAgentCommunicationWithinThreshold"] = type(
        "OtherAgentCommunicationWithinThreshold", (),
        {"_get_generic_uuid": staticmethod(lambda: "other_agent_communication_within_threshold")},
    )
    definitions(HB / "utils/common.py", ns, {"CustomNormal", "GaussianNet", "CustomFixedCategorical", "CategoricalNet"})
    definitions(HB / "rl/ppo/policy.py", ns, {"PolicyActionData", "Policy", "NetPolicy", "CriticHead", "Net", "get_aux_modules"})
    definitions(HB / "rl/ddppo/policy/resnet_policy.py", ns, {"PointNavResNetPolicy", "PointNavResNetNet", "ResNetEncoder"})
    comm_key = "agent_2_other_agent_communication_within_threshold"
    cfg = OmegaConf.create({
        "habitat_baselines": {"phase": "baseline", "traj_encoder": "mlp", "out_dim_trajectory": 128},
        "habitat": {"task": {"lab_sensors": {comm_key: {"communication_complexity": "complete"}} if has_communication else {}}},
    })
    policy_cfg = OmegaConf.create({
        "action_distribution_type": "gaussian",
        "action_dist": {"action_activation": "tanh", "use_softplus": False,
                        "use_log_std": True, "use_std_param": True, "clamp_std": True,
                        "min_log_std": -5, "max_log_std": 2, "log_std_init": 0.0},
    })
    obs_space = spaces.Dict(OrderedDict(
        (key, spaces.Box(0, 1, (240, 228, 1), dtype=np.float32))
        for key in ["articulated_agent_arm_depth", "spot_head_stereo_depth_sensor", "humanoid_detector_sensor"]
    ))
    if has_communication:
        obs_space.spaces[comm_key] = spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)
    policy = ns["PointNavResNetPolicy"](
        obs_space, spaces.Box(-1, 1, (2,), dtype=np.float32),
        hidden_size=512, num_recurrent_layers=2, rnn_type="LSTM",
        policy_config=policy_cfg, config=cfg,
    ).eval()
    observations = {key: torch.zeros(2, *space.shape) for key, space in obs_space.spaces.items()}
    return policy, observations
