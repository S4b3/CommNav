"""Create natural-language COMM training data from structured observations."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from habitat_baselines.rl.ppo.llm_communication import (
    DATA_COLLECTION_SYSTEM_PROMPT,
    CoordinateToTextGenerator,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = THIS_DIR / "communication_data" / "communication_data_padded.csv"
DEFAULT_OUTPUT_CSV = THIS_DIR / "communication_data" / "communication_data_prompts.csv"
COMMUNICATION_COLUMNS = (
    "has_seen_target",
    "steps_ago",
    "where_seen",
    "target_direction",
    "agent_trajectory",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Translate structured COMM observations into natural language."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument(
        "--base-url",
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    parser.add_argument("--model", default="gemini-2.0-flash")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--sample-every", type=int, default=50)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=5)
    return parser.parse_args()


def row_key(row):
    return tuple(row[column] for column in COMMUNICATION_COLUMNS)


def read_processed_rows(output_csv):
    if not output_csv.exists():
        return set()
    with output_csv.open(newline="", encoding="utf-8") as output_file:
        return {row_key(row) for row in csv.DictReader(output_file)}


def select_rows(input_csv, processed, start_index, sample_every, limit):
    with input_csv.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        missing_columns = set(COMMUNICATION_COLUMNS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"Input CSV is missing required columns: {sorted(missing_columns)}"
            )

        selected = []
        for index, row in enumerate(reader):
            if index < start_index or (index - start_index) % sample_every:
                continue
            if row_key(row) in processed:
                continue
            selected.append(row)
            if limit is not None and len(selected) >= limit:
                break
        return selected, list(reader.fieldnames or ())


def main():
    args = parse_args()
    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive.")
    if args.sample_every <= 0:
        raise ValueError("--sample-every must be positive.")
    if args.start_index < 0:
        raise ValueError("--start-index cannot be negative.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")

    generator = CoordinateToTextGenerator(
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        system_prompt=DATA_COLLECTION_SYSTEM_PROMPT,
        user_prompt_style="data_collection",
    )
    processed = read_processed_rows(args.output_csv)
    pending, input_columns = select_rows(
        args.input_csv,
        processed,
        args.start_index,
        args.sample_every,
        args.limit,
    )
    if not pending:
        print("No unprocessed rows matched the selection.")
        return
    if "response" in input_columns:
        raise ValueError("Input CSV already contains a response column.")

    def annotate(row):
        row = dict(row)
        row["response"] = generator.generate(
            [row[column] for column in COMMUNICATION_COLUMNS]
        )
        return row

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output_csv.exists() or args.output_csv.stat().st_size == 0
    with args.output_csv.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=input_columns + ["response"])
        if write_header:
            writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            results = executor.map(annotate, pending)
            for result in tqdm(results, total=len(pending), desc="Collecting prompts"):
                writer.writerow(result)
                output_file.flush()


if __name__ == "__main__":
    main()
