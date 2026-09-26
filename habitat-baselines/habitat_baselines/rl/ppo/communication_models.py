from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F


class MultiLayerRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class SpaceTemporalMLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class CommunicationModule(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        input_dim: int,
        output_dim: int,
        freeze: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.mlr_model = MultiLayerRegressor(input_dim, output_dim)
        if freeze:
            freeze_module(self)

    def forward(
        self, agent_trajectory: torch.Tensor, other_features: torch.Tensor
    ) -> torch.Tensor:
        encoded_trajectory = self.encoder(
            agent_trajectory.reshape(agent_trajectory.size(0), -1)
        )
        encoded_trajectory = encoded_trajectory.reshape(encoded_trajectory.size(0), -1)
        if other_features.dim() == 1:
            other_features = other_features.unsqueeze(0)
        if other_features.shape[0] != encoded_trajectory.shape[0]:
            raise ValueError(
                "Mismatched batch size between trajectory encoding and other features: "
                f"{encoded_trajectory.shape[0]} vs {other_features.shape[0]}"
            )
        combined_input = torch.cat((encoded_trajectory, other_features), dim=1)
        return self.mlr_model(combined_input)


class MultiLayerRegressorText(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 2048)
        self.fc2 = nn.Linear(2048, 1024)
        self.fc3 = nn.Linear(1024, 512)
        self.fc4 = nn.Linear(512, 256)
        self.fc5 = nn.Linear(256, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        return self.fc5(x)


class CommunicationModuleText(nn.Module):
    def __init__(
        self,
        pretrained_model_name: str,
        output_dim: int,
        local_files_only: bool = False,
        freeze_encoder: bool = True,
        freeze: bool = False,
    ):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise ImportError(
                "Text COMM requires the optional 'transformers' package."
            ) from error
        self.encoder = AutoModel.from_pretrained(
            pretrained_model_name,
            local_files_only=local_files_only,
        )
        if freeze_encoder:
            freeze_module(self.encoder)
        embed_dim = self.encoder.config.hidden_size
        self.regressor = MultiLayerRegressorText(embed_dim, output_dim)
        if freeze:
            freeze_module(self)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        embed = getattr(outputs, "pooler_output", None)
        if embed is None:
            embed = outputs.last_hidden_state[:, 0, :]
        return self.regressor(embed)


def freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def load_checkpoint_state_dict(
    checkpoint_path: Union[str, Path],
    preferred_keys: Iterable[str] = ("state_dict", "model_state_dict"),
) -> dict[str, torch.Tensor]:
    state_dict, _ = _load_checkpoint(checkpoint_path, preferred_keys)
    return state_dict


def _load_checkpoint(
    checkpoint_path: Union[str, Path],
    preferred_keys: Iterable[str] = ("state_dict", "model_state_dict"),
) -> Tuple[dict[str, torch.Tensor], Mapping[str, Any]]:
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Communication checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in preferred_keys:
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return _normalize_state_dict(value, checkpoint_path), checkpoint
        return _normalize_state_dict(checkpoint, checkpoint_path), {}
    raise TypeError(
        f"Unsupported checkpoint format at {checkpoint_path}: {type(checkpoint).__name__}"
    )


def _normalize_state_dict(
    state_dict: Mapping[str, object], checkpoint_path: Path
) -> dict[str, torch.Tensor]:
    if not state_dict or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state_dict.items()
    ):
        raise ValueError(
            f"No model state_dict was found in communication checkpoint {checkpoint_path}."
        )

    normalized = dict(state_dict)
    if all(key.startswith("module.") for key in normalized):
        normalized = {
            key.removeprefix("module."): value for key, value in normalized.items()
        }
    return normalized


def _checkpoint_model_config(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    model_config = checkpoint.get("model_config", {})
    if not isinstance(model_config, Mapping):
        raise ValueError("Communication checkpoint model_config must be a mapping.")
    return model_config


def _validate_metadata_value(
    model_config: Mapping[str, Any],
    key: str,
    expected: Any,
    checkpoint_path: Union[str, Path],
) -> None:
    if key in model_config and model_config[key] != expected:
        raise ValueError(
            f"Checkpoint {checkpoint_path} declares {key}={model_config[key]!r}, "
            f"but runtime requires {expected!r}."
        )


def build_numeric_communication_module(
    checkpoint_path: Union[str, Path],
    device: Union[torch.device, str],
    freeze: bool = True,
) -> CommunicationModule:
    state_dict, checkpoint = _load_checkpoint(checkpoint_path)
    required_shapes = {
        "encoder.fc1.weight": 2,
        "encoder.fc3.weight": 2,
        "mlr_model.fc1.weight": 2,
        "mlr_model.fc4.weight": 2,
    }
    for key, dimensions in required_shapes.items():
        if key not in state_dict or state_dict[key].dim() != dimensions:
            raise ValueError(
                f"Checkpoint {checkpoint_path} is not a compatible MLP COMM checkpoint: "
                f"missing or invalid {key}."
            )

    trajectory_input_dim = state_dict["encoder.fc1.weight"].shape[1]
    encoder_output_dim = state_dict["encoder.fc3.weight"].shape[0]
    regressor_input_dim = state_dict["mlr_model.fc1.weight"].shape[1]
    output_dim = state_dict["mlr_model.fc4.weight"].shape[0]
    if trajectory_input_dim % 3 != 0:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has a trajectory width that is not divisible by 3."
        )
    if regressor_input_dim != encoder_output_dim + 8:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not use the expected eight structured "
            "COMM features."
        )
    if output_dim != 3:
        raise ValueError(
            f"Checkpoint {checkpoint_path} outputs {output_dim} values; CommNav requires 3."
        )

    model_config = _checkpoint_model_config(checkpoint)
    _validate_metadata_value(model_config, "encoder_type", "MLP", checkpoint_path)
    _validate_metadata_value(
        model_config, "sequence_length", trajectory_input_dim // 3, checkpoint_path
    )
    _validate_metadata_value(
        model_config, "trajectory_dimension", 3, checkpoint_path
    )
    _validate_metadata_value(
        model_config,
        "encoder_hidden_dimension",
        state_dict["encoder.fc1.weight"].shape[0],
        checkpoint_path,
    )
    _validate_metadata_value(model_config, "output_dimension", 3, checkpoint_path)

    encoder = SpaceTemporalMLPEncoder(
        input_dim=trajectory_input_dim,
        hidden_dim=state_dict["encoder.fc1.weight"].shape[0],
        output_dim=encoder_output_dim,
    )
    module = CommunicationModule(
        encoder=encoder,
        input_dim=regressor_input_dim,
        output_dim=output_dim,
        freeze=freeze,
    ).to(device)
    module.load_state_dict(state_dict)
    module.eval()
    return module


def build_text_communication_module(
    checkpoint_path: Union[str, Path],
    pretrained_model_name: str,
    device: Union[torch.device, str],
    max_length: int,
) -> CommunicationModuleText:
    """Load the frozen text encoder and its trained COMM regression head."""
    state_dict, checkpoint = _load_checkpoint(checkpoint_path)
    output_weight = state_dict.get("regressor.fc5.weight")
    if (
        output_weight is None
        or output_weight.dim() != 2
        or output_weight.shape[0] != 3
    ):
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not a compatible 3D text COMM checkpoint."
        )
    model_config = _checkpoint_model_config(checkpoint)
    _validate_metadata_value(
        model_config, "pretrained_model", pretrained_model_name, checkpoint_path
    )
    _validate_metadata_value(model_config, "max_length", max_length, checkpoint_path)
    _validate_metadata_value(model_config, "output_dimension", 3, checkpoint_path)
    module = CommunicationModuleText(
        pretrained_model_name=pretrained_model_name,
        output_dim=3,
        local_files_only=True,
        freeze_encoder=True,
        freeze=True,
    ).to(device)
    module.load_state_dict(state_dict)
    module.eval()
    return module
