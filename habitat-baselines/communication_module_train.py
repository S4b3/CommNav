import argparse
import ast
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.data.distributed import DistributedSampler

from habitat_baselines.rl.ppo.communication_models import (
    CommunicationModule,
    SpaceTemporalMLPEncoder,
)

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_CSV = THIS_DIR / "communication_data" / "communication_data_full.csv"
DEFAULT_OUTPUT_DIR = THIS_DIR / "comm_checkpoints" / "numeric"
DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_EPOCHS = 200
DEFAULT_HIDDEN_DIM = 64
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_GRAD_CLIP_NORM = 1.0
DEFAULT_SCHEDULER_FACTOR = 0.5
DEFAULT_SCHEDULER_PATIENCE = 5
DEFAULT_SEQUENCE_LENGTH = 100
DEFAULT_TRAIN_SPLIT = 0.7
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_SEED = 42
REQUIRED_COLUMNS = {
    "has_seen_target",
    "steps_ago",
    "where_seen",
    "target_direction",
    "agent_trajectory",
    "gt_target_location",
}


def save_checkpoint(state, filename):
    torch.save(state, filename)
    print(f"Saved checkpoint: {filename}")


def build_encoder(input_dim, hidden_dim, sequence_length):
    return (
        SpaceTemporalMLPEncoder(
            input_dim=sequence_length * input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
        ),
        "MLP",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the structured CommNav communication module."
    )
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--grad-clip-norm", type=float, default=DEFAULT_GRAD_CLIP_NORM
    )
    parser.add_argument(
        "--scheduler-factor", type=float, default=DEFAULT_SCHEDULER_FACTOR
    )
    parser.add_argument(
        "--scheduler-patience", type=int, default=DEFAULT_SCHEDULER_PATIENCE
    )
    parser.add_argument("--train-split", type=float, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--val-split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def validate_args(args):
    if not args.data_csv.is_file():
        raise FileNotFoundError(f"Communication data not found: {args.data_csv}")
    if args.batch_size <= 0 or args.num_epochs <= 0:
        raise ValueError("--batch-size and --num-epochs must be positive.")
    if args.hidden_dim <= 0 or args.sequence_length <= 0:
        raise ValueError("--hidden-dim and --sequence-length must be positive.")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip_norm <= 0:
        raise ValueError("Optimizer values must be positive (weight decay may be zero).")
    if not 0 < args.scheduler_factor < 1 or args.scheduler_patience < 0:
        raise ValueError("Scheduler factor must be in (0, 1) and patience non-negative.")
    if args.train_split <= 0 or args.val_split <= 0:
        raise ValueError("--train-split and --val-split must be positive.")
    if args.train_split + args.val_split >= 1:
        raise ValueError("Train and validation splits must leave a test split.")


def setup_distributed():
    if "SLURM_LOCALID" in os.environ and "SLURM_NTASKS" in os.environ:
        local_rank = int(os.environ["SLURM_LOCALID"])
        global_rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        if "MASTER_ADDR" not in os.environ:
            try:
                os.environ["MASTER_ADDR"] = os.environ["SLURM_LAUNCH_NODE_IPADDR"]
            except KeyError as error:
                raise RuntimeError(
                    "Distributed SLURM training requires MASTER_ADDR or "
                    "SLURM_LAUNCH_NODE_IPADDR."
                ) from error
        os.environ.setdefault("MASTER_PORT", "12355")
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        global_rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))

    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, rank=global_rank, world_size=world_size)

    return local_rank, global_rank, world_size, distributed


def cleanup(distributed):
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def get_device(local_rank):
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        return device
    return torch.device("cpu")


def wrap_model(model, distributed, local_rank):
    if distributed:
        device_ids = [local_rank] if torch.cuda.is_available() else None
        return DDP(model, device_ids=device_ids)
    return model


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def train_model(
    encoder,
    train_loader,
    val_loader,
    device,
    local_rank,
    global_rank,
    distributed,
    encoder_type,
    num_epochs,
    output_dir,
    sequence_length,
    learning_rate,
    weight_decay,
    grad_clip_norm,
    scheduler_factor,
    scheduler_patience,
    training_config,
    mlr_output_dim=3,
):
    encoder.train()

    sample_input = torch.randn(1, sequence_length, 3).to(device)
    if encoder_type == "MLP":
        sample_input = sample_input.view(1, -1)
    encoded_sample = encoder(sample_input)
    encoded_dim = encoded_sample.reshape(encoded_sample.size(0), -1).size(1)

    input_dim = encoded_dim + train_loader.dataset[0][0].size(0) - (sequence_length * 3)
    model = CommunicationModule(encoder, input_dim, mlr_output_dim).to(device)
    model = wrap_model(model, distributed, local_rank)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=scheduler_factor,
        patience=scheduler_patience,
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_model_state = None
    feature_width = sequence_length * 3
    checkpoint_path = output_dir / f"best_model_{encoder_type}Encoder.pth"

    for epoch in range(num_epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        start_time = time.time()
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_data, target_data = batch
            input_data, target_data = input_data.to(device), target_data.to(device)
            agent_trajectory = input_data[:, -feature_width:].reshape(-1, sequence_length, 3)
            other_features = input_data[:, :-feature_width]

            optimizer.zero_grad()
            model_output = model(agent_trajectory, other_features)
            loss = criterion(model_output, target_data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip_norm
            )
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        if distributed:
            reduced_train_loss = torch.tensor(train_loss, device=device)
            dist.all_reduce(reduced_train_loss, op=dist.ReduceOp.SUM)
            train_loss = (reduced_train_loss / dist.get_world_size()).item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_data, target_data = batch
                input_data, target_data = input_data.to(device), target_data.to(device)
                agent_trajectory = input_data[:, -feature_width:].reshape(-1, sequence_length, 3)
                other_features = input_data[:, :-feature_width]

                model_output = model(agent_trajectory, other_features)
                loss = criterion(model_output, target_data)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        if distributed:
            reduced_val_loss = torch.tensor(val_loss, device=device)
            dist.all_reduce(reduced_val_loss, op=dist.ReduceOp.SUM)
            val_loss = (reduced_val_loss / dist.get_world_size()).item()
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in unwrap_model(model).state_dict().items()
            }
            if global_rank == 0:
                output_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = {
                    "epoch": epoch + 1,
                    "state_dict": best_model_state,
                    "best_val_loss": best_val_loss,
                    "optimizer": optimizer.state_dict(),
                    "model_config": {
                        "encoder_type": encoder_type,
                        "sequence_length": sequence_length,
                        "trajectory_dimension": 3,
                        "encoder_hidden_dimension": encoder.fc1.out_features,
                        "output_dimension": mlr_output_dim,
                    },
                    "training_config": training_config,
                }
                save_checkpoint(checkpoint, checkpoint_path)

        elapsed_time = time.time() - start_time
        remaining_time = elapsed_time * (num_epochs - epoch - 1)

        if global_rank == 0:
            print(
                f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_loss:.4f}"
            )
            print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
            print(
                f"Elapsed Time: {elapsed_time:.2f}s, "
                f"Estimated Time Remaining: {remaining_time:.2f}s"
            )
            if epoch % 10 == 0:
                print(
                    f"Model output mean: {model_output.mean().item():.4f}, "
                    f"std: {model_output.std().item():.4f}"
                )
                print(
                    f"Target mean: {target_data.mean().item():.4f}, "
                    f"std: {target_data.std().item():.4f}"
                )

    if best_model_state is not None:
        unwrap_model(model).load_state_dict(best_model_state)
    return model


def make_split_sizes(dataset_len, train_split, val_split):
    train_size = int(train_split * dataset_len)
    val_size = int(val_split * dataset_len)
    test_size = dataset_len - train_size - val_size
    return train_size, val_size, test_size


def make_sampler(dataset, distributed, global_rank, world_size, seed, shuffle):
    if distributed:
        return DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=global_rank,
            seed=seed,
            shuffle=shuffle,
        )
    return None


def make_loader(dataset, batch_size, sampler, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle and sampler is None,
    )


def evaluate_model(model, data_loader, device, sequence_length, distributed):
    model.eval()
    criterion = nn.MSELoss()
    feature_width = sequence_length * 3
    loss_sum = 0.0
    with torch.no_grad():
        for input_data, target_data in data_loader:
            input_data = input_data.to(device)
            target_data = target_data.to(device)
            trajectory = input_data[:, -feature_width:].reshape(
                -1, sequence_length, 3
            )
            other_features = input_data[:, :-feature_width]
            loss_sum += criterion(
                model(trajectory, other_features), target_data
            ).item()

    loss_and_batches = torch.tensor(
        [loss_sum, len(data_loader)], dtype=torch.float64, device=device
    )
    if distributed:
        dist.all_reduce(loss_and_batches, op=dist.ReduceOp.SUM)
    return (loss_and_batches[0] / loss_and_batches[1]).item()


def main():
    args = parse_args()
    validate_args(args)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    local_rank, global_rank, world_size, distributed = setup_distributed()
    device = get_device(local_rank)

    if global_rank == 0:
        print("Reading CSV")
    df = pd.read_csv(args.data_csv)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing_columns)}")

    if global_rank == 0:
        print("...Preparing CSV...")
    has_seen_target = torch.tensor(
        df["has_seen_target"].astype(int).values, dtype=torch.int64
    ).reshape(-1, 1)
    steps_ago = torch.tensor(df["steps_ago"].astype(int).values, dtype=torch.int64).reshape(-1, 1)

    df["where_seen"] = df["where_seen"].apply(ast.literal_eval)
    df["target_direction"] = df["target_direction"].apply(ast.literal_eval)

    where_seen = torch.tensor(df["where_seen"].tolist(), dtype=torch.float32)
    target_direction = torch.tensor(df["target_direction"].tolist(), dtype=torch.float32)

    def pad_or_truncate(trajectory):
        if len(trajectory) > args.sequence_length:
            return trajectory[: args.sequence_length]
        return trajectory + [[0.0, 0.0, 0.0]] * (args.sequence_length - len(trajectory))

    df["agent_trajectory"] = df["agent_trajectory"].apply(ast.literal_eval).apply(pad_or_truncate)
    agent_trajectory = torch.tensor(df["agent_trajectory"].tolist(), dtype=torch.float32)

    df["gt_target_location"] = df["gt_target_location"].apply(ast.literal_eval)
    gt_target_location = torch.tensor(df["gt_target_location"].tolist(), dtype=torch.float32)

    flattened_trajectory = agent_trajectory.view(agent_trajectory.size(0), -1)
    input_tensor = torch.cat(
        (has_seen_target, steps_ago, where_seen, target_direction, flattened_trajectory),
        dim=1,
    )
    ground_truth = gt_target_location

    if global_rank == 0:
        print("Creating Tensor Dataset")
    dataset = TensorDataset(input_tensor, ground_truth)

    train_size, val_size, test_size = make_split_sizes(
        len(dataset), args.train_split, args.val_split
    )
    if min(train_size, val_size, test_size) == 0:
        raise ValueError(
            "Dataset is too small for the requested train/validation/test splits."
        )
    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    if global_rank == 0:
        print(f"Train dataset has {train_size} rows")
        print(f"val dataset has {val_size} rows")
        print(f"test dataset has {test_size} rows")

    train_sampler = make_sampler(
        train_dataset, distributed, global_rank, world_size, args.seed, shuffle=True
    )
    val_sampler = make_sampler(
        val_dataset, distributed, global_rank, world_size, args.seed, shuffle=False
    )
    test_sampler = make_sampler(
        test_dataset, distributed, global_rank, world_size, args.seed, shuffle=False
    )

    if global_rank == 0:
        print("Creating dataloaders")
    train_loader = make_loader(
        train_dataset, args.batch_size, train_sampler, shuffle=True
    )
    val_loader = make_loader(val_dataset, args.batch_size, val_sampler)
    test_loader = make_loader(test_dataset, args.batch_size, test_sampler)

    input_dim = 3
    encoder, encoder_name = build_encoder(
        input_dim, args.hidden_dim, args.sequence_length
    )
    encoder = encoder.to(device)

    if global_rank == 0:
        print(f"Training with {encoder_name} Encoder")
    model = train_model(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        local_rank=local_rank,
        global_rank=global_rank,
        distributed=distributed,
        encoder_type=encoder_name,
        num_epochs=args.num_epochs,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        scheduler_factor=args.scheduler_factor,
        scheduler_patience=args.scheduler_patience,
        training_config={
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_epochs": args.num_epochs,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip_norm": args.grad_clip_norm,
            "scheduler_factor": args.scheduler_factor,
            "scheduler_patience": args.scheduler_patience,
            "train_split": args.train_split,
            "val_split": args.val_split,
        },
        mlr_output_dim=3,
    )
    test_loss = evaluate_model(
        model,
        test_loader,
        device,
        args.sequence_length,
        distributed,
    )
    if global_rank == 0:
        print(f"Test MSE: {test_loss:.6f}")

    cleanup(distributed)


if __name__ == "__main__":
    main()
