import argparse
import ast
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from habitat_baselines.rl.ppo.communication_models import CommunicationModuleText

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_CSV = THIS_DIR / "communication_data" / "communication_data_prompts.csv"
DEFAULT_PRETRAINED_MODEL = "google-bert/bert-base-uncased"
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 0.001
DEFAULT_NUM_EPOCHS = 1000
DEFAULT_MAX_LENGTH = 128
DEFAULT_TRAIN_SPLIT = 0.8
DEFAULT_VAL_SPLIT = 0.1
DEFAULT_SCHEDULER_FACTOR = 0.5
DEFAULT_SCHEDULER_PATIENCE = 5
DEFAULT_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_CHECKPOINT_PATH = (
    THIS_DIR / "comm_checkpoints" / "text" / "best_text_comm_checkpoint_01_bigger.pt"
)


class TextDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, max_length=128):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        target = self.targets[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "target": torch.tensor(target, dtype=torch.float32),
        }


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    required_columns = {"response", "gt_target_location"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing_columns)}")
    df["gt_target_location"] = df["gt_target_location"].apply(ast.literal_eval)
    texts = df["response"].tolist()
    targets = df["gt_target_location"].tolist()
    return texts, targets


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the text-based CommNav communication module."
    )
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV)
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--pretrained-model", default=DEFAULT_PRETRAINED_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--num-epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--train-split", type=float, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--val-split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument(
        "--scheduler-factor", type=float, default=DEFAULT_SCHEDULER_FACTOR
    )
    parser.add_argument(
        "--scheduler-patience", type=int, default=DEFAULT_SCHEDULER_PATIENCE
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data_csv.is_file():
        raise FileNotFoundError(f"Communication data not found: {args.data_csv}")
    if min(args.batch_size, args.num_epochs, args.lr, args.max_length) <= 0:
        raise ValueError(
            "--batch-size, --num-epochs, --lr, and --max-length must be positive."
        )
    if args.train_split <= 0 or args.val_split <= 0:
        raise ValueError("--train-split and --val-split must be positive.")
    if args.train_split + args.val_split >= 1:
        raise ValueError("Train and validation splits must leave a test split.")
    if not 0 < args.scheduler_factor < 1 or args.scheduler_patience < 0:
        raise ValueError("Scheduler factor must be in (0, 1) and patience non-negative.")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print("loading data...")
    texts, targets = load_data(args.data_csv)
    if len(texts) < 10:
        raise ValueError("Text COMM training requires at least 10 rows.")
    print("splitting data...")
    holdout_split = 1.0 - args.train_split
    test_split = holdout_split - args.val_split
    train_texts, temp_texts, train_targets, temp_targets = train_test_split(
        texts,
        targets,
        test_size=holdout_split,
        random_state=args.seed,
    )
    val_texts, test_texts, val_targets, test_targets = train_test_split(
        temp_texts,
        temp_targets,
        test_size=test_split / holdout_split,
        random_state=args.seed,
    )
    print(
        f"train: {len(train_texts)}, val: {len(val_texts)}, "
        f"test: {len(test_texts)}"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model, local_files_only=True
    )
    train_ds = TextDataset(
        train_texts, train_targets, tokenizer, max_length=args.max_length
    )
    val_ds = TextDataset(val_texts, val_targets, tokenizer, max_length=args.max_length)
    test_ds = TextDataset(
        test_texts, test_targets, tokenizer, max_length=args.max_length
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    print("building model...")
    model = CommunicationModuleText(
        pretrained_model_name=args.pretrained_model,
        output_dim=3,
        local_files_only=True,
        freeze_encoder=True,
        freeze=False,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
    )
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Input dimension: {model.encoder.config.hidden_size}")
    print(f"Number of trainable parameters: {num_trainable}")
    best_val_loss = float("inf")
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    print("training...")
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["target"].to(DEVICE)

            preds = model(input_ids, attn_mask)
            loss = criterion(preds, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
        train_loss /= len(train_loader)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attn_mask = batch["attention_mask"].to(DEVICE)
                targets = batch["target"].to(DEVICE)

                preds = model(input_ids, attn_mask)
                val_loss += criterion(preds, targets).item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch}/{args.num_epochs}  Train Loss: {train_loss:.4f}  "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "model_config": {
                        "pretrained_model": args.pretrained_model,
                        "max_length": train_ds.max_length,
                        "output_dimension": 3,
                    },
                    "training_config": {
                        "seed": args.seed,
                        "batch_size": args.batch_size,
                        "num_epochs": args.num_epochs,
                        "learning_rate": args.lr,
                        "train_split": args.train_split,
                        "val_split": args.val_split,
                        "scheduler_factor": args.scheduler_factor,
                        "scheduler_patience": args.scheduler_patience,
                    },
                },
                args.checkpoint_path,
            )
            print(f"Saved best checkpoint (epoch {epoch}, val_loss {val_loss:.4f})")

    print("Training complete. Loading best model for evaluation...")
    checkpoint = torch.load(
        args.checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Evaluating on test set...")
    test_loss = 0.0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["target"].to(DEVICE)

            preds = model(input_ids, attn_mask)
            test_loss += criterion(preds, targets).item()
    test_loss /= len(test_loader)
    print(f"Test Loss: {test_loss:.4f}")

if __name__ == "__main__":
    main()
