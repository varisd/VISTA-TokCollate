#!/usr/bin/env python3
"""Tokenize a TSV corpus split and pack token IDs into fixed-length sequences."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_BATCH_SIZE = 4096
DEFAULT_LOG_INTERVAL_DOCS = 250_000
BOS_CANDIDATES = ("<bos>", "<cls>", "<s>")
EOS_CANDIDATES = ("<eos>", "<sep>", "</s>")
UNK_CANDIDATES = ("<UNK>", "<unk>")

# Worker-local state for multiprocessing evolutionary tokenization
_WORKER_TOKENIZER = None
_WORKER_VOCAB_TO_ID: dict[str, int] | None = None
_WORKER_UNK_ID: int | None = None


def iter_tsv_texts(path: Path) -> Iterator[str]:
    """Yield non-empty text records from a `bytes\tlanguage\ttext` TSV file."""
    if path.suffix.lower() != ".tsv":
        raise ValueError(f"Unsupported input format for {path}. Expected a .tsv file.")

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            parts = line.split("\t", maxsplit=2)
            if len(parts) < 3:
                raise ValueError(
                    f"TSV row in {path} at line {line_number} must have 3 columns: bytes, language, text."
                )

            if parts[0].strip().lower() == "bytes" and parts[1].strip().lower() in {"lang", "language"}:
                continue

            text = parts[2]
            if text.strip():
                yield text


def resolve_special_token_id(tokenizer: Tokenizer, candidates: tuple[str, ...]) -> int | None:
    """Return the first matching special token ID present in the tokenizer vocabulary."""
    for token in candidates:
        token_id = tokenizer.token_to_id(token)
        if token_id is not None:
            return int(token_id)
    return None


def iter_batches(records: Iterator[str], batch_size: int) -> Iterator[list[str]]:
    """Group an iterator of strings into fixed-size lists."""
    batch: list[str] = []
    for record in records:
        batch.append(record)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def load_evolutionary_vocabulary(vocabulary_path: Path) -> tuple[list[str], str, dict[str, float] | None]:
    """Load evolutionary vocabulary.json and return (vocabulary, tokenizer_type, token_costs)."""
    data = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    vocabulary = data.get("vocabulary")
    if not isinstance(vocabulary, list) or not vocabulary:
        raise ValueError(f"Invalid vocabulary payload in {vocabulary_path}")
    tokenizer_type = str(data.get("tokenizer_type", "greedy"))
    token_costs = data.get("token_costs")
    if token_costs is not None and not isinstance(token_costs, dict):
        raise ValueError(f"Invalid token_costs in {vocabulary_path}")
    return vocabulary, tokenizer_type, token_costs


def build_evolutionary_tokenizer(vocabulary: list[str], tokenizer_type: str, token_costs: dict[str, float] | None):
    """Create a Rust-backed evolutionary tokenizer instance."""
    try:
        from tokenizer import GreedyTokenizer, PathPieceTokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Could not import Rust tokenizer bindings. Build/install them in evolutionary-tokenizer "
            "(for example: cd evolutionary-tokenizer && maturin develop --release)."
        ) from exc

    if tokenizer_type == "greedy":
        return GreedyTokenizer(vocabulary)
    if tokenizer_type == "pathpiece":
        return PathPieceTokenizer(vocabulary, None, token_costs)
    raise ValueError(f"Unsupported evolutionary tokenizer_type in vocabulary.json: {tokenizer_type}")


def resolve_special_token_id_from_vocab(vocab_to_id: dict[str, int], candidates: tuple[str, ...]) -> int | None:
    for token in candidates:
        token_id = vocab_to_id.get(token)
        if token_id is not None:
            return token_id
    return None


def _encode_doc_ids_evolutionary(
    text: str,
    evolutionary_tokenizer,
    vocab_to_id: dict[str, int],
    unk_id: int | None,
) -> list[int]:
    tokens = evolutionary_tokenizer.tokenize(text)
    if not tokens:
        return []

    doc_ids: list[int] = []
    for token in tokens:
        token_id = vocab_to_id.get(token)
        if token_id is None:
            if unk_id is None:
                raise ValueError(
                    f"Tokenizer produced unknown token {token!r}, but vocabulary has no {UNK_CANDIDATES} token."
                )
            token_id = unk_id
        doc_ids.append(token_id)
    return doc_ids


def _init_evolutionary_worker(
    vocabulary: list[str],
    evolutionary_tokenizer_type: str,
    token_costs: dict[str, float] | None,
    unk_id: int | None,
) -> None:
    global _WORKER_TOKENIZER, _WORKER_VOCAB_TO_ID, _WORKER_UNK_ID
    _WORKER_TOKENIZER = build_evolutionary_tokenizer(
        vocabulary, evolutionary_tokenizer_type, token_costs
    )
    _WORKER_VOCAB_TO_ID = {token: idx for idx, token in enumerate(vocabulary)}
    _WORKER_UNK_ID = unk_id


def _tokenize_batch_evolutionary(texts: list[str]) -> list[list[int]]:
    assert _WORKER_TOKENIZER is not None and _WORKER_VOCAB_TO_ID is not None
    return [
        _encode_doc_ids_evolutionary(text, _WORKER_TOKENIZER, _WORKER_VOCAB_TO_ID, _WORKER_UNK_ID)
        for text in texts
    ]


def _append_and_flush_sequences(
    *,
    doc_ids: list[int],
    buffer: list[int],
    out_handle,
    bos_id: int | None,
    eos_id: int | None,
    max_seq_len: int,
    max_segments: int,
    segments_written: int,
) -> tuple[list[int], int]:
    if not doc_ids:
        return buffer, segments_written

    if bos_id is not None:
        buffer.append(bos_id)
    buffer.extend(doc_ids)
    if eos_id is not None:
        buffer.append(eos_id)

    while len(buffer) >= max_seq_len:
        if max_segments > 0 and segments_written >= max_segments:
            break
        chunk = buffer[:max_seq_len]
        buffer = buffer[max_seq_len:]
        out_handle.write(" ".join(map(str, chunk)) + "\n")
        segments_written += 1

    return buffer, segments_written


def pack_tsv_to_token_ids_evolutionary(
    *,
    input_tsv: Path,
    vocabulary: list[str],
    evolutionary_tokenizer_type: str,
    token_costs: dict[str, float] | None,
    vocab_to_id: dict[str, int],
    output_path: Path,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_segments: int = -1,
    prepend_cls: bool = False,
    include_sep: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 1,
    log_interval_docs: int = DEFAULT_LOG_INTERVAL_DOCS,
) -> tuple[int, int]:
    """Pack token IDs using evolutionary tokenizer vocabulary/token mapping across `num_workers`."""
    if not input_tsv.exists():
        raise FileNotFoundError(f"Input TSV not found: {input_tsv}")
    if max_seq_len <= 0:
        raise ValueError("--max-seq-len must be positive.")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if num_workers <= 0:
        raise ValueError("--num-workers must be positive.")

    bos_id = resolve_special_token_id_from_vocab(vocab_to_id, BOS_CANDIDATES) if prepend_cls else None
    eos_id = resolve_special_token_id_from_vocab(vocab_to_id, EOS_CANDIDATES) if include_sep else None
    unk_id = resolve_special_token_id_from_vocab(vocab_to_id, UNK_CANDIDATES)

    if prepend_cls and bos_id is None:
        logger.warning("Requested --prepend-cls, but none of %s exist in vocabulary.", BOS_CANDIDATES)
    if include_sep and eos_id is None:
        logger.warning("Requested --include-sep, but none of %s exist in vocabulary.", EOS_CANDIDATES)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer: list[int] = []
    segments_written = 0
    docs_processed = 0
    next_log_doc = log_interval_docs
    start_time = time.monotonic()

    batches = iter_batches(iter_tsv_texts(input_tsv), batch_size=batch_size)

    with output_path.open("w", encoding="utf-8") as out_handle:
        if num_workers == 1:
            evo_tokenizer = build_evolutionary_tokenizer(vocabulary, evolutionary_tokenizer_type, token_costs)
            for text_batch in batches:
                if max_segments > 0 and segments_written >= max_segments:
                    break
                for text in text_batch:
                    if max_segments > 0 and segments_written >= max_segments:
                        break
                    doc_ids = _encode_doc_ids_evolutionary(text, evo_tokenizer, vocab_to_id, unk_id)
                    if not doc_ids:
                        continue
                    buffer, segments_written = _append_and_flush_sequences(
                        doc_ids=doc_ids,
                        buffer=buffer,
                        out_handle=out_handle,
                        bos_id=bos_id,
                        eos_id=eos_id,
                        max_seq_len=max_seq_len,
                        max_segments=max_segments,
                        segments_written=segments_written,
                    )
                    docs_processed += 1
                    if log_interval_docs > 0 and docs_processed >= next_log_doc:
                        elapsed = max(time.monotonic() - start_time, 1e-6)
                        logger.info(
                            "Progress: %d docs processed, %d segments written (%.1f docs/s)",
                            docs_processed,
                            segments_written,
                            docs_processed / elapsed,
                        )
                        next_log_doc += log_interval_docs
        else:
            with mp.Pool(
                processes=num_workers,
                initializer=_init_evolutionary_worker,
                initargs=(vocabulary, evolutionary_tokenizer_type, token_costs, unk_id),
            ) as pool:
                for encoded_batch in pool.imap(_tokenize_batch_evolutionary, batches, chunksize=1):
                    if max_segments > 0 and segments_written >= max_segments:
                        break
                    for doc_ids in encoded_batch:
                        if max_segments > 0 and segments_written >= max_segments:
                            break
                        if not doc_ids:
                            continue
                        buffer, segments_written = _append_and_flush_sequences(
                            doc_ids=doc_ids,
                            buffer=buffer,
                            out_handle=out_handle,
                            bos_id=bos_id,
                            eos_id=eos_id,
                            max_seq_len=max_seq_len,
                            max_segments=max_segments,
                            segments_written=segments_written,
                        )
                        docs_processed += 1
                        if log_interval_docs > 0 and docs_processed >= next_log_doc:
                            elapsed = max(time.monotonic() - start_time, 1e-6)
                            logger.info(
                                "Progress: %d docs processed, %d segments written (%.1f docs/s, workers=%d)",
                                docs_processed,
                                segments_written,
                                docs_processed / elapsed,
                                num_workers,
                            )
                            next_log_doc += log_interval_docs

    return docs_processed, segments_written


def pack_tsv_to_token_ids(
    *,
    input_tsv: Path,
    tokenizer: Tokenizer,
    output_path: Path,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_segments: int = -1,
    prepend_cls: bool = False,
    include_sep: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[int, int]:
    """Stream TSV documents, batch-encode them, and write packed sequences of length `max_seq_len`."""
    if not input_tsv.exists():
        raise FileNotFoundError(f"Input TSV not found: {input_tsv}")
    if max_seq_len <= 0:
        raise ValueError("--max-seq-len must be positive.")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    bos_id = resolve_special_token_id(tokenizer, BOS_CANDIDATES) if prepend_cls else None
    eos_id = resolve_special_token_id(tokenizer, EOS_CANDIDATES) if include_sep else None

    if prepend_cls and bos_id is None:
        logger.warning("Requested --prepend-cls, but none of %s exist in vocabulary.", BOS_CANDIDATES)
    if include_sep and eos_id is None:
        logger.warning("Requested --include-sep, but none of %s exist in vocabulary.", EOS_CANDIDATES)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer: list[int] = []
    segments_written = 0
    docs_processed = 0

    with output_path.open("w", encoding="utf-8") as out_handle:
        for text_batch in iter_batches(iter_tsv_texts(input_tsv), batch_size=batch_size):
            if max_segments > 0 and segments_written >= max_segments:
                break

            encodings = tokenizer.encode_batch(text_batch, add_special_tokens=False)
            for encoding in encodings:
                if max_segments > 0 and segments_written >= max_segments:
                    break

                doc_ids = encoding.ids
                if not doc_ids:
                    continue

                buffer, segments_written = _append_and_flush_sequences(
                    doc_ids=doc_ids,
                    buffer=buffer,
                    out_handle=out_handle,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    max_seq_len=max_seq_len,
                    max_segments=max_segments,
                    segments_written=segments_written,
                )
                docs_processed += 1

    return docs_processed, segments_written


def parse_args() -> argparse.Namespace:
    default_workers = min(16, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Tokenize a TSV dataset split and pack token IDs into fixed-length sequences."
    )
    parser.add_argument(
        "--input-tsv",
        type=Path,
        required=True,
        help="Input TSV split file (bytes\tlanguage\ttext).",
    )
    parser.add_argument(
        "--tokenizer-prefix",
        type=Path,
        default=Path("data/tokenizers-natural/base"),
        help="Prefix path used when saving tokenizers (<prefix>.<tokenizer-type>.<vocab-size>/tokenizer.json).",
    )
    parser.add_argument(
        "--tokenizer-type",
        type=str,
        required=True,
        help="Tokenizer family name.",
    )
    parser.add_argument(
        "--tokenizer-vocabulary",
        type=int,
        required=True,
        help="Vocabulary size of the trained tokenizer.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output path. Defaults to <input-tsv-dir>/<stem>.<type>.<vocab>.packed.txt",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=DEFAULT_MAX_SEQ_LEN,
        help="Fixed token sequence length per packed output line.",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=-1,
        help="Maximum packed sequences to write (-1 for unlimited).",
    )
    parser.add_argument(
        "--prepend-cls",
        action="store_true",
        help="Prepend BOS/CLS token ID before each document.",
    )
    parser.add_argument(
        "--include-sep",
        action="store_true",
        help="Append EOS/SEP token ID after each document.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of documents encoded per batch.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help="Number of worker processes for evolutionary tokenization.",
    )
    parser.add_argument(
        "--log-interval-docs",
        type=int,
        default=DEFAULT_LOG_INTERVAL_DOCS,
        help="Log progress every N documents (0 to disable).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer_dir = Path(
        f"{args.tokenizer_prefix}.{args.tokenizer_type}.{args.tokenizer_vocabulary}"
    ).resolve()
    if not tokenizer_dir.exists():
        raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")

    output_path = (
        args.output
        if args.output is not None
        else args.input_tsv.parent
        / f"{args.input_tsv.stem}.{args.tokenizer_type}.{args.tokenizer_vocabulary}.packed.txt"
    )

    logger.info("Packing %s -> %s (max_seq_len=%d)", args.input_tsv, output_path, args.max_seq_len)

    if args.tokenizer_type == "evolutionary" or args.tokenizer_type.startswith("evolutionary."):
        vocabulary_path = (tokenizer_dir / "vocabulary.json").resolve()
        if not vocabulary_path.exists():
            raise FileNotFoundError(f"Evolutionary vocabulary file not found: {vocabulary_path}")

        logger.info("Loading evolutionary tokenizer vocabulary: %s", vocabulary_path)
        vocabulary, evolutionary_tokenizer_type, token_costs = load_evolutionary_vocabulary(vocabulary_path)
        evo_tokenizer = build_evolutionary_tokenizer(vocabulary, evolutionary_tokenizer_type, token_costs)
        del evo_tokenizer
        vocab_to_id = {token: idx for idx, token in enumerate(vocabulary)}

        docs_processed, segments_written = pack_tsv_to_token_ids_evolutionary(
            input_tsv=args.input_tsv.resolve(),
            vocabulary=vocabulary,
            evolutionary_tokenizer_type=evolutionary_tokenizer_type,
            token_costs=token_costs,
            vocab_to_id=vocab_to_id,
            output_path=output_path.resolve(),
            max_seq_len=args.max_seq_len,
            max_segments=args.max_segments,
            prepend_cls=args.prepend_cls,
            include_sep=args.include_sep,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            log_interval_docs=args.log_interval_docs,
        )
    else:
        tokenizer_path = (tokenizer_dir / "tokenizer.json").resolve()
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

        logger.info("Loading tokenizer: %s", tokenizer_path)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        docs_processed, segments_written = pack_tsv_to_token_ids(
            input_tsv=args.input_tsv.resolve(),
            tokenizer=tokenizer,
            output_path=output_path.resolve(),
            max_seq_len=args.max_seq_len,
            max_segments=args.max_segments,
            prepend_cls=args.prepend_cls,
            include_sep=args.include_sep,
            batch_size=args.batch_size,
        )

    logger.info(
        "Completed packing: %d documents -> %d packed sequences of %d tokens (%s)",
        docs_processed,
        segments_written,
        args.max_seq_len,
        output_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
