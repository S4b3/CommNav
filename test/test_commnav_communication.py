import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from habitat_baselines.rl.ppo.communication_models import (
    CommunicationModule,
    SpaceTemporalMLPEncoder,
    build_numeric_communication_module,
)
from habitat_baselines.rl.ppo.llm_communication import CoordinateToTextGenerator
from habitat_baselines.rl.ppo.ppo_trainer import PPOTrainer
from habitat_baselines.rl.ppo.single_agent_access_mgr import SingleAgentAccessMgr


def _numeric_module():
    encoder = SpaceTemporalMLPEncoder(input_dim=30, hidden_dim=32, output_dim=16)
    return CommunicationModule(
        encoder=encoder,
        input_dim=24,
        output_dim=3,
    )


@pytest.mark.parametrize("envelope", ["raw", "state_dict", "model_state_dict", "ddp"])
def test_numeric_comm_checkpoint_formats(tmp_path, envelope):
    expected = _numeric_module().state_dict()
    if envelope == "raw":
        checkpoint = expected
    elif envelope == "ddp":
        checkpoint = {"state_dict": {f"module.{key}": value for key, value in expected.items()}}
    else:
        checkpoint = {envelope: expected, "epoch": 3}

    checkpoint_path = tmp_path / f"{envelope}.pth"
    torch.save(checkpoint, checkpoint_path)
    loaded = build_numeric_communication_module(checkpoint_path, device="cpu")

    assert loaded.encoder.fc1.in_features == 30
    assert loaded.encoder.fc1.out_features == 32
    assert loaded.encoder.fc3.out_features == 16
    for key, expected_value in expected.items():
        torch.testing.assert_close(loaded.state_dict()[key], expected_value)


def test_numeric_checkpoint_rejects_conflicting_metadata(tmp_path):
    checkpoint_path = tmp_path / "bad_metadata.pth"
    torch.save(
        {
            "state_dict": _numeric_module().state_dict(),
            "model_config": {"sequence_length": 100},
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="sequence_length"):
        build_numeric_communication_module(checkpoint_path, device="cpu")


def test_partial_policy_checkpoint_overlap_copies_enlarged_input():
    manager = object.__new__(SingleAgentAccessMgr)
    manager._actor_critic = torch.nn.Linear(5, 3)
    manager._updater = None
    manager._lr_scheduler = None
    original_extra_columns = manager._actor_critic.weight[:, 3:].detach().clone()
    source = torch.nn.Linear(3, 3)

    manager.load_partial_state_dict({"state_dict": source.state_dict()})

    torch.testing.assert_close(manager._actor_critic.weight[:, :3], source.weight)
    torch.testing.assert_close(
        manager._actor_critic.weight[:, 3:], original_extra_columns
    )
    torch.testing.assert_close(manager._actor_critic.bias, source.bias)


def test_numeric_strategy_preserves_feature_and_trajectory_flow():
    trainer = object.__new__(PPOTrainer)
    trainer.communication_mode = "numeric"
    trainer.communication_module = _numeric_module().eval()
    trainer.device = torch.device("cpu")
    trainer.communication_device = torch.device("cpu")

    communication_info = [
        True,
        4,
        [1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0],
        [[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
    ]
    result = trainer.process_communication(communication_info)

    features = torch.tensor([[1.0, 4.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0]])
    trajectory = torch.zeros(1, 10, 3)
    trajectory[:, :2] = torch.tensor(communication_info[4])
    with torch.inference_mode():
        expected = trainer.communication_module(trajectory, features).squeeze(0).numpy()
    np.testing.assert_allclose(result, expected)


def test_legacy_preencoded_observation_bypasses_comm_module():
    trainer = object.__new__(PPOTrainer)
    trainer.communication_module = None
    communication = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)

    result = trainer.process_communication(communication)

    torch.testing.assert_close(result, torch.from_numpy(communication))


def test_llm_text_strategy_routes_generated_text_through_text_comm():
    trainer = object.__new__(PPOTrainer)
    trainer.communication_mode = "llm_text"
    trainer.device = torch.device("cpu")
    trainer.config = SimpleNamespace(
        habitat_baselines=SimpleNamespace(
            communication_text_max_length=16,
            communication_llm_trajectory_length=4,
        )
    )
    generated = {}

    class FakeGenerator:
        def generate(self, communication_info):
            generated["communication_info"] = communication_info
            return "I saw them to my left."

    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            generated["text"] = text
            generated["tokenizer_kwargs"] = kwargs
            return {
                "input_ids": torch.ones(1, 16, dtype=torch.long),
                "attention_mask": torch.ones(1, 16, dtype=torch.long),
            }

    class FakeTextComm(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            assert input_ids.shape == attention_mask.shape == (1, 16)
            return torch.tensor([[1.0, 2.0, 3.0]])

    trainer.coordinate_to_text = FakeGenerator()
    trainer.comm_tokenizer = FakeTokenizer()
    trainer.communication_module = FakeTextComm()
    communication_info = [False, 0, [0, 0, 0], [0, 0, 0], [[0, 0, 0]]]

    result = trainer.process_communication(communication_info)

    np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])
    normalized_info = generated["communication_info"]
    assert float(normalized_info[0]) == 0.0
    assert float(normalized_info[1]) == 0.0
    assert tuple(normalized_info[4].shape) == (1, 4, 3)
    torch.testing.assert_close(normalized_info[4][0, 1:], torch.zeros(3, 3))
    assert generated["text"] == "I saw them to my left."
    assert generated["tokenizer_kwargs"]["max_length"] == 16


def test_llm_text_generation_is_explicit_and_serializes_coordinates(monkeypatch):
    request = {}

    class FakeCompletions:
        def create(self, **kwargs):
            request.update(kwargs)
            message = SimpleNamespace(content="  I saw them to my left.  ")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class FakeOpenAI:
        def __init__(self, api_key, base_url, timeout, max_retries):
            request["api_key"] = api_key
            request["base_url"] = base_url
            request["timeout"] = timeout
            request["max_retries"] = max_retries
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("TEST_COMM_API_KEY", "test-secret")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    generator = CoordinateToTextGenerator(
        api_key_env="TEST_COMM_API_KEY",
        base_url="https://provider.invalid/v1",
        model="test-model",
        max_tokens=32,
        timeout_seconds=5,
        max_retries=1,
    )

    result = generator.generate(
        [True, 4, np.array([1.0, 0.0, 2.0]), [0.0, 0.0, 1.0], [[0, 0, 0]]]
    )

    assert result == "I saw them to my left."
    assert request["model"] == "test-model"
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 32
    assert "x_l=[1.0, 0.0, 2.0]" in request["messages"][1]["content"]

    collector = CoordinateToTextGenerator(
        api_key_env="TEST_COMM_API_KEY",
        base_url="https://provider.invalid/v1",
        model="test-model",
        max_tokens=32,
        timeout_seconds=5,
        max_retries=1,
        system_prompt="collector prompt",
        user_prompt_style="data_collection",
    )
    collector.generate([False, 3, [0, 0, 0], [1, 0, 0], [[0, 0, 0]]])
    assert request["messages"][0]["content"] == "collector prompt"
    assert "x_h: False, x_t: 3" in request["messages"][1]["content"]


def test_llm_text_generation_requires_configured_api_key(monkeypatch):
    monkeypatch.delenv("MISSING_COMM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISSING_COMM_API_KEY"):
        CoordinateToTextGenerator(
            api_key_env="MISSING_COMM_API_KEY",
            base_url="https://provider.invalid/v1",
            model="test-model",
            max_tokens=32,
            timeout_seconds=5,
            max_retries=1,
        )
