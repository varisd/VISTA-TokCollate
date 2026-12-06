#!/usr/bin/env python3
"""Externally shuffle a large TSV corpus globally with bounded memory and split into train/valid.

Uses a two-pass random bucket scatter-gather algorithm:
1. Pass 1 (Scatter): Stream rows and route each row to one of N bucket files at random,
   breaking up contiguous language blocks with near-zero RAM overhead.
2. Pass 2 (Gather): Load one bucket at a time into RAM, shuffle it in-place, and write
   a proportional slice to .valid.tsv and the remainder to .train.tsv.

Expected TSV format (no header or optional header):
    bytes\tlanguage\ttext
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

DEFAULT_VALID_RATIO = 0.01
DEFAULT_MIN_VALID_SAMPLES = 100
DEFAULT_MAX_VALID_SAMPLES = 5000
DEFAULT_SEED = 42
DEFAULT_NUM_BUCKETS = 512  # ~100 MB per bucket on a 50 GB file (~300 MB Python RAM)


def iter_tsv_rows(path: Path) -> Iterator[str]:
    """Yield validated raw TSV lines (bytes\tlanguage\ttext)."""
    if path.suffix.lower() != ".tsv":
        raise ValueError(f"Unsupported corpus format for {path}. Expected a .tsv file.")

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            fields = line.split("\t", 2)
            if len(fields) < 3:
                raise ValueError(
                    f"TSV row in {path} at line {line_number} must have 3 tab-separated columns: bytes, language, text."
                )

            if fields[0].strip().lower() == "bytes" and fields[1].strip().lower() in {"lang", "language"}:
                continue

            if fields[2].strip():
                yield f"{fields[0].strip()}\t{fields[1].strip()}\t{fields[2]}\n"


def compute_valid_count(total: int, valid_ratio: float, min_valid_samples: int, max_valid_samples: int) -> int:
    if total <= 1:
        return 0
    valid_count = max(1, int(round(total * valid_ratio)))
    valid_count = max(min_valid_samples, valid_count)
    valid_count = min(valid_count, max_valid_samples, total - 1)
    return valid_count


def _scatter_to_buckets(
    input_path: Path,
    bucket_dir: Path,
    *,
    num_buckets: int,
    rng: random.Random,
) -> tuple[list[Path], list[int]]:
    """Pass 1: Distribute rows randomly across num_buckets files using minimal RAM."""
    bucket_paths = [bucket_dir / f"bucket_{i:04d}.tsv" for i in range(num_buckets)]
    bucket_counts = [0] * num_buckets
    # Use a 1 MB write buffer per bucket handle to keep disk I/O sequential and fast
    handles = [p.open("w", encoding="utf-8", buffering=1024 * 1024) for p in bucket_paths]

    try:
        for row in iter_tsv_rows(input_path):
            idx = rng.randrange(num_buckets)
            handles[idx].write(row)
            bucket_counts[idx] += 1
    finally:
        for handle in handles:
            handle.close()

    return bucket_paths, bucket_counts


def shuffle_tsv_file(
    input_path: Path,
    output_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    temp_dir: Path | None = None,
    keep_temp: bool = False,
) -> int:
    """Globally shuffle a TSV file with bounded memory via random bucket scatter-gather."""
    if not input_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {input_path}")
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")

    base_temp_dir = temp_dir if temp_dir is not None else input_path.parent
    base_temp_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    bucket_dir = None

    try:
        bucket_dir = Path(tempfile.mkdtemp(prefix=f"{input_path.stem}_shuffle_buckets_", dir=str(base_temp_dir)))
        logger.info("Pass 1/2: Scattering %s across %d random buckets...", input_path, num_buckets)
        bucket_paths, bucket_counts = _scatter_to_buckets(
            input_path, bucket_dir, num_buckets=num_buckets, rng=rng
        )
        total_rows = sum(bucket_counts)
        if total_rows == 0:
            raise ValueError(f"No usable rows found in {input_path}.")

        bucket_order = list(range(num_buckets))
        rng.shuffle(bucket_order)

        logger.info("Pass 2/2: Shuffling individual buckets in RAM and writing %s...", output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as out_handle:
            for idx in bucket_order:
                if bucket_counts[idx] == 0:
                    continue
                lines = bucket_paths[idx].read_text(encoding="utf-8").splitlines(keepends=True)
                rng.shuffle(lines)
                out_handle.writelines(lines)
                del lines
                if not keep_temp:
                    bucket_paths[idx].unlink(missing_ok=True)
    finally:
        if not keep_temp and bucket_dir is not None and bucket_dir.exists():
            shutil.rmtree(bucket_dir, ignore_errors=True)

    return total_rows


def shuffle_and_split_dataset(
    input_path: Path,
    *,
    valid_ratio: float = DEFAULT_VALID_RATIO,
    min_valid_samples: int = DEFAULT_MIN_VALID_SAMPLES,
    max_valid_samples: int = DEFAULT_MAX_VALID_SAMPLES,
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = None,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    temp_dir: Path | None = None,
    keep_temp: bool = False,
) -> tuple[Path, Path, int, int]:
    """Globally shuffle a TSV corpus externally and split into .train.tsv and .valid.tsv."""
    if not input_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {input_path}")
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")

    out_dir = output_dir if output_dir is not None else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    scratch_base = Path(temp_dir) if temp_dir is not None else out_dir
    scratch_base.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    bucket_dir = Path(tempfile.mkdtemp(prefix=f"{input_path.stem}_shuffle_", dir=str(scratch_base)))
    try:
        logger.info("Pass 1/2: Scattering %s across %d random buckets...", input_path, num_buckets)
        bucket_paths, bucket_counts = _scatter_to_buckets(
            input_path, bucket_dir, num_buckets=num_buckets, rng=rng
        )
        total_rows = sum(bucket_counts)
        if total_rows == 0:
            raise ValueError(f"No usable rows found in {input_path}.")

        target_valid = compute_valid_count(total_rows, valid_ratio, min_valid_samples, max_valid_samples)

        train_path = out_dir / f"{input_path.stem}.train.tsv"
        valid_path = out_dir / f"{input_path.stem}.valid.tsv"

        bucket_order = list(range(num_buckets))
        rng.shuffle(bucket_order)

        logger.info(
            "Pass 2/2: Shuffling buckets in RAM and splitting %d valid / %d train rows...",
            target_valid,
            total_rows - target_valid,
        )
        train_written = 0
        valid_written = 0
        remaining_rows = total_rows

        with train_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as train_handle, \
             valid_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as valid_handle:
            for idx in bucket_order:
                count = bucket_counts[idx]
                if count == 0:
                    continue

                lines = bucket_paths[idx].read_text(encoding="utf-8").splitlines(keepends=True)
                rng.shuffle(lines)

                # Allocate validation rows proportionally across buckets so valid.tsv is globally mixed
                remaining_valid = target_valid - valid_written
                if remaining_valid > 0 and remaining_rows > 0:
                    bucket_valid = int(round(remaining_valid * (len(lines) / remaining_rows)))
                    bucket_valid = min(bucket_valid, remaining_valid, len(lines))
                else:
                    bucket_valid = 0

                if bucket_valid > 0:
                    valid_handle.writelines(lines[:bucket_valid])
                    valid_written += bucket_valid

                if bucket_valid < len(lines):
                    train_handle.writelines(lines[bucket_valid:])
                    train_written += len(lines) - bucket_valid

                remaining_rows -= len(lines)
                del lines
                if not keep_temp:
                    bucket_paths[idx].unlink(missing_ok=True)
    finally:
        if not keep_temp and bucket_dir.exists():
            shutil.rmtree(bucket_dir, ignore_errors=True)

    return train_path, valid_path, train_written, valid_written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Globally shuffle a TSV corpus (bytes\tlanguage\ttext) with bounded RAM and split into .train.tsv / .valid.tsv."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .tsv corpus file.")
    parser.add_argument("--output-dir", type=Path, help="Output directory (defaults to input file directory).")
    parser.add_argument("--valid-ratio", type=float, default=DEFAULT_VALID_RATIO, help="Validation fraction (default: 0.01).")
    parser.add_argument("--min-valid-samples", type=int, default=DEFAULT_MIN_VALID_SAMPLES, help="Minimum validation rows.")
    parser.add_argument("--max-valid-samples", type=int, default=DEFAULT_MAX_VALID_SAMPLES, help="Maximum validation rows.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument(
        "--num-buckets",
        type=int,
        default=DEFAULT_NUM_BUCKETS,
        help="Number of temporary buckets for external shuffle (default: 512; increase to reduce peak RAM).",
    )
    parser.add_argument("--temp-dir", type=Path, help="Temporary directory for external shuffle buckets (e.g., node-local /tmp or scratch).")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary buckets for debugging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_path, valid_path, train_count, valid_count = shuffle_and_split_dataset(
        args.input,
        valid_ratio=args.valid_ratio,
        min_valid_samples=args.min_valid_samples,
        max_valid_samples=args.max_valid_samples,
        seed=args.seed,
        output_dir=args.output_dir,
        num_buckets=args.num_buckets,
        temp_dir=args.temp_dir,
        keep_temp=args.keep_temp,
    )

    logger.info("Total usable rows: %d", train_count + valid_count)
    logger.info("Train rows: %d -> %s", train_count, train_path)
    logger.info("Valid rows: %d -> %s", valid_count, valid_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
