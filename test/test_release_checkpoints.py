"""CPU artifact tests; no Habitat-Sim, dataset, provider API, or downloads.

Run explicitly: python -m pytest -q test/test_release_checkpoints.py
The text test substitutes only pretrained-asset discovery with a real BERT
architecture; all released encoder and regressor tensors are loaded strictly.
"""

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from release_policy_support import HB, load_file, make_policy, trainer_communication_methods


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "habitat-baselines/habitat_baselines/rl/ppo/communication_models.py"
spec = importlib.util.spec_from_file_location("release_communication_models", MODEL_PATH)
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)
NUMERIC = ROOT / "habitat-baselines/comm_checkpoints/numeric/comm_numeric_mlp.pth"
TEXT = ROOT / "habitat-baselines/comm_checkpoints/text/comm_text_bert.pth"
NAVIGATION = ROOT / "checkpoints/comm_nav/commnav_policy.pth"


@pytest.fixture(scope="module", autouse=True)
def single_threaded_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _artifact(path):
    assert path.is_file(), f"Missing release artifact: {path.relative_to(ROOT)} (run python scripts/download_checkpoints.py)"
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.fixture(scope="module")
def numeric():
    checkpoint = _artifact(NUMERIC)
    return models.build_numeric_communication_module(NUMERIC, "cpu"), checkpoint["state_dict"]


@pytest.mark.parametrize("batch_size", [1, 4])
def test_numeric_matches_historical_mlp_equations(numeric, batch_size):
    module, state = numeric
    generator = torch.Generator().manual_seed(42)
    trajectory = torch.randn(batch_size, 100, 3, generator=generator)
    features = torch.randn(batch_size, 8, generator=generator)
    assert module.encoder.fc1.in_features == 300
    assert not module.training
    assert all(not p.requires_grad for p in module.parameters())
    # Historical encoder: 300 -> 64 -> 64 -> 64, then concatenate x_h/t/l/d.
    x = trajectory.flatten(1)
    for i in range(1, 4):
        x = F.linear(x, state[f"encoder.fc{i}.weight"], state[f"encoder.fc{i}.bias"])
        if i < 3:
            x = F.relu(x)
    x = torch.cat((x, features), dim=1)
    for i in range(1, 5):
        x = F.linear(x, state[f"mlr_model.fc{i}.weight"], state[f"mlr_model.fc{i}.bias"])
        if i < 4:
            x = F.relu(x)
    with torch.inference_mode():
        actual = module(trajectory, features if batch_size > 1 else features[0])
    torch.testing.assert_close(actual, x, rtol=0, atol=0)
    assert torch.isfinite(actual).all()


def test_text_checkpoint_strict_load_and_real_bert_forward(monkeypatch):
    from transformers import AutoModel, BertConfig, BertModel

    state = _artifact(TEXT)["model_state_dict"]

    def local_encoder(name, *, local_files_only):
        assert name == "google-bert/bert-base-uncased"
        assert local_files_only
        return BertModel(BertConfig(attn_implementation="eager"))

    monkeypatch.setattr(AutoModel, "from_pretrained", local_encoder)
    module = models.build_text_communication_module(
        TEXT, "google-bert/bert-base-uncased", "cpu", max_length=128
    )
    assert len(module.state_dict()) == len(state)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert not module.training
    assert all(not p.requires_grad for p in module.parameters())
    # Fixed valid token IDs with padding exercise the actual attention mask.
    ids = torch.tensor([[101, 1045, 2387, 2068, 102] + [0] * 123])
    mask = (ids != 0).long()
    with torch.inference_mode():
        expected = module.encoder(input_ids=ids, attention_mask=mask).pooler_output
        for i in range(1, 6):
            expected = F.linear(expected, state[f"regressor.fc{i}.weight"], state[f"regressor.fc{i}.bias"])
            if i < 5:
                expected = F.relu(expected)
        actual = module(ids, mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (1, 3)
    assert torch.isfinite(actual).all()


def test_navigation_artifact_and_shared_coordinate_input():
    checkpoint = _artifact(NAVIGATION)
    assert checkpoint.get("config") is None
    assert set(checkpoint) == {0, 1, 2, "config", "extra_state"}
    assert checkpoint[1]["state_dict"] == checkpoint[2]["state_dict"] == {}
    state = checkpoint[0]["state_dict"]
    assert state["net.visual_encoder.backbone.conv1.0.weight"].shape == (32, 3, 7, 7)
    assert state["net.state_encoder.rnn.weight_ih_l0"].shape == (2048, 547)
    assert state["action_distribution.mu_maybe_std.weight"].shape == (2, 512)
    assert all(torch.isfinite(value).all() for value in state.values())
    rnn = torch.nn.LSTM(547, 512, num_layers=2).eval()
    prefix = "net.state_encoder.rnn."
    rnn.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    # Both frontends deliver a three-coordinate tensor to this same LSTM.
    x = torch.zeros(1, 2, 547)
    x[:, :, -3:] = torch.tensor([[1.0, 0.0, 2.0], [-2.0, 0.0, 4.0]])
    with torch.inference_mode():
        output, _ = rnn(x)
        action = F.linear(output, state["action_distribution.mu_maybe_std.weight"], state["action_distribution.mu_maybe_std.bias"]).tanh()
    assert action.shape == (1, 2, 2)
    assert torch.isfinite(action).all()


@pytest.mark.parametrize("has_communication", [False, True])
def test_full_policy_forward_and_commnav_strict_loading(monkeypatch, has_communication):
    policy, observations = make_policy(monkeypatch, has_communication)
    if has_communication:
        state = _artifact(NAVIGATION)[0]["state_dict"]
        policy.load_state_dict(state, strict=True)
        assert policy.net.state_encoder.rnn.input_size == 547
    else:
        # Regression: the baseline must not reserve three absent COMM inputs.
        assert policy.net.state_encoder.rnn.input_size == 544
    with torch.inference_mode():
        result = policy.act(
            observations, torch.zeros(2, 4, 512), torch.zeros(2, 2),
            torch.ones(2, 1, dtype=torch.bool), deterministic=True,
        )
    assert result.actions.shape == (2, 2)
    assert torch.isfinite(result.actions).all()


@pytest.mark.parametrize("length", [1, 100, 137])
def test_numeric_trainer_preserves_feature_order_and_history(numeric, length):
    trainer = trainer_communication_methods()
    trainer.communication_mode = "numeric"
    trainer.communication_module = numeric[0]
    trainer.communication_device = torch.device("cpu")
    history = np.arange(length * 3, dtype=np.float32).reshape(length, 3)
    info = [True, 4, [1, 2, 3], [4, 5, 6], history]
    actual = trainer.process_communication(info)
    padded = torch.zeros(1, 100, 3)
    padded[0, :min(length, 100)] = torch.from_numpy(history[:100])
    with torch.inference_mode():
        expected = numeric[0](padded, torch.tensor([1., 4., 1., 2., 3., 4., 5., 6.]))
    np.testing.assert_array_equal(actual, expected[0].numpy())


def test_text_trainer_routes_only_structured_observations_to_provider():
    trainer = trainer_communication_methods()
    trainer.communication_mode = "llm_text"
    trainer.device = torch.device("cpu")
    trainer.config = SimpleNamespace(habitat_baselines=SimpleNamespace(
        communication_llm_trajectory_length=100, communication_text_max_length=128,
    ))
    calls = []

    def generate(info):
        assert info[4].shape == (1, 100, 3)
        calls.append("provider")
        return "I saw the target on my left."

    def tokenize(text, **kwargs):
        assert text == "I saw the target on my left."
        assert kwargs["max_length"] == 128
        calls.append("tokenizer")
        return {"input_ids": torch.ones(1, 128, dtype=torch.long), "attention_mask": torch.ones(1, 128, dtype=torch.long)}

    class TextModule(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            calls.append("text_module")
            return torch.tensor([[1., 0., 2.]])

    trainer.coordinate_to_text = SimpleNamespace(generate=generate)
    trainer.comm_tokenizer = tokenize
    trainer.communication_module = TextModule()
    known = np.array([3., 0., 4.], dtype=np.float32)
    np.testing.assert_array_equal(trainer.process_communication(known), known)
    assert not calls
    result = trainer.process_communication([True, 4, [1, 0, 2], [0, 0, 1], [[0, 0, 0]]])
    np.testing.assert_array_equal(result, [1., 0., 2.])
    assert calls == ["provider", "tokenizer", "text_module"]


def test_reset_observations_are_converted_before_batching():
    path = HB / "rl/ppo/habitat_evaluator.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HabitatEvaluator")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_agent"]
    tree.body = [cls]
    key = "agent_2_other_agent_communication_within_threshold"
    structured = [True, 2, [0, 0, 0], [0, 0, 1], [[0, 0, 0]]]

    class BatchReached(Exception):
        pass

    def batch(observations, *, device):
        np.testing.assert_array_equal(observations[0][key], [1., 2., 3.])
        assert observations[1] == {}
        raise BatchReached

    ns = {"batch_obs": batch}
    exec(compile(tree, str(path), "exec"), ns)
    envs = SimpleNamespace(reset=lambda: [{key: structured}, {}], post_step=lambda obs: obs)
    with pytest.raises(BatchReached):
        ns["HabitatEvaluator"]().evaluate_agent(
            None, envs, None, 0, 0, None, "cpu", None, None, None,
            lambda info: np.array([1., 2., 3.]),
        )


def test_provider_request_uses_env_key_and_configured_model(monkeypatch):
    llm = load_file("release_llm", HB / "rl/ppo/llm_communication.py")
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Go left."))])

    def client(**kwargs):
        assert kwargs["api_key"] == "test-only"
        assert kwargs["base_url"] == "https://provider.invalid/v1"
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setenv("RELEASE_TEST_API_KEY", "test-only")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    generator = llm.CoordinateToTextGenerator(
        "RELEASE_TEST_API_KEY", "https://provider.invalid/v1", "test-model", 128, 30, 2,
    )
    result = generator.generate([True, 2, [1, 0, 2], [0, 0, 1], [[0, 0, 0]]])
    assert result == "Go left."
    assert requests[0]["model"] == "test-model"
    assert requests[0]["temperature"] == 0
    monkeypatch.delenv("RELEASE_TEST_API_KEY")
    with pytest.raises(RuntimeError, match="RELEASE_TEST_API_KEY"):
        llm.CoordinateToTextGenerator("RELEASE_TEST_API_KEY", "https://provider.invalid/v1", "test-model", 128, 30, 2)


def test_published_artifact_hashes():
    for line in (ROOT / "ARTIFACTS.sha256").read_text().splitlines():
        expected, relative_path = line.split(maxsplit=1)
        digest = hashlib.sha256()
        with (ROOT / relative_path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == expected, relative_path
