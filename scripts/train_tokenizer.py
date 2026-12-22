#!/usr/bin/env python3
"""Train a tokenizer from a TSV corpus (bytes\tlanguage\ttext) and save it under an output prefix.

Supported tokenizer families:
- bpe: standard byte-level BPE
- wordpiece: byte-level WordPiece tokenizer
- parity_aware_bpe: byte-level Parity-Aware BPE (using native ParityBpeTrainer and --ratios JSON)
- evolutionary: evolutionary PathPiece tokenizer (UFAL evolutionary-tokenizer submodule + FLORES-200)

Default save locations:
    data/tokenizers/tokenizer.<tokenizer_type>.<vocab_size>
    data/tokenizers/tokenizer.evolutionary.<evo_config>.<vocab_size>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.decoders import Replace
from tokenizers.decoders import Sequence as DecoderSequence
from tokenizers.models import BPE, WordPiece
from tokenizers.normalizers import NFKC, Sequence
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer, ParityBpeTrainer, WordPieceTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_PREFIX = Path("data/tokenizers/tokenizer")
DEFAULT_SPECIAL_TOKENS = ["<unk>", "<pad>", "<bos>", "<eos>", "<mask>"]
MAX_DOC_CHARS = 50_000
DEFAULT_EVO_MAX_BYTES_PER_LANG = 50_000_000  # 50 MB per language (~2.5 GB total across 49 languages)
READY_MARKER_NAME = ".ready.json"

# Pareto-optimal configurations adapted from the evolutionary-tokenizer benchmark frontier.
# compression=1.0 anchors the scale; parity terms express the trade-off against compression.
EVO_CONFIGS: dict[str, dict[str, float | int]] = {
    "c1.0_p0": {
        "compression": 1.0,
        "cross_lingual_consistency": 0.0,
        "tail_cost": 0.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.0,
    },
    "c1.0_p2": {
        "compression": 1.0,
        "cross_lingual_consistency": 2.0,
        "tail_cost": 0.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.0,
    },
    "c1.0_p5": {
        "compression": 1.0,
        "cross_lingual_consistency": 5.0,
        "tail_cost": 0.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.0,
    },
    "t20_p0": {
        "compression": 1.0,
        "cross_lingual_consistency": 0.0,
        "tail_cost": 20.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.5,
    },
    "t20_p18": {
        "compression": 1.0,
        "cross_lingual_consistency": 18.0,
        "tail_cost": 20.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.5,
    },
    "q50_t20_p35": {
        "compression": 1.0,
        "cross_lingual_consistency": 35.0,
        "tail_cost": 20.0,
        "cvar_k": 10,
        "ngram_per_language_fraction": 0.5,
    },
}


def iter_tsv_records(
    corpus_path: Path,
    *,
    max_lines: int | None = None,
    max_bytes: int | None = None,
    target_lang: str | None = None,
) -> Iterator[tuple[str, str]]:
    """Stream (language, text) pairs from a .tsv file (bytes\tlanguage\ttext)."""
    if corpus_path.suffix.lower() != ".tsv":
        raise ValueError(f"Expected a .tsv corpus file, got: {corpus_path}")

    bytes_read = 0
    lines_read = 0

    with corpus_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if max_lines is not None and lines_read >= max_lines:
                break

            line_bytes = len(raw_line.encode("utf-8"))
            if max_bytes is not None and (bytes_read + line_bytes) > max_bytes:
                break

            bytes_read += line_bytes
            lines_read += 1

            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            fields = line.split("\t", 2)
            if len(fields) < 3:
                raise ValueError(
                    f"TSV row in {corpus_path} at line {line_number} must have 3 columns: bytes, language, text."
                )

            if fields[0].strip().lower() == "bytes" and fields[1].strip().lower() in {"lang", "language"}:
                continue

            lang = fields[1].strip()
            if target_lang is not None and lang != target_lang:
                continue

            text = fields[2]
            if text.strip():
                if len(text) > MAX_DOC_CHARS:
                    text = text[:MAX_DOC_CHARS]
                yield lang, text


def batch_iterator(
    corpus_path: Path,
    batch_size: int = 10_000,
    max_lines: int | None = None,
    max_bytes: int | None = None,
    target_lang: str | None = None,
) -> Iterator[list[str]]:
    """Stream batches of text strings from a TSV corpus without loading it into RAM."""
    batch: list[str] = []
    for _, text in iter_tsv_records(
        corpus_path, max_lines=max_lines, max_bytes=max_bytes, target_lang=target_lang
    ):
        batch.append(text)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def load_ratios(ratios_path: Path) -> dict[str, float]:
    """Load flat {lang: ratio} mapping from a .ratios.json file."""
    if not ratios_path.exists():
        raise FileNotFoundError(f"Ratios file not found: {ratios_path}")
    data = json.loads(ratios_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected a non-empty JSON object in {ratios_path}")
    ratios = {str(k): float(v) for k, v in data.items() if float(v) > 0.0}
    if not ratios:
        raise ValueError(f"No positive language ratios found in {ratios_path}")
    return ratios


def slugify_language(language: str) -> str:
    """Convert language labels to filesystem-safe names."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", language.strip())
    return value or "unknown"


def _pair_with_flores(
    language_files: dict[str, Path],
    flores_dir: Path,
    corpus_path: Path,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Pair extracted per-language files with matching FLORES-200 dev and devtest files."""
    mono_files: list[Path] = []
    dev_files: list[Path] = []
    devtest_files: list[Path] = []
    skipped_langs: list[str] = []

    for lang_key in sorted(language_files.keys()):
        dev_path = flores_dir / f"{lang_key}.dev.txt"
        devtest_path = flores_dir / f"{lang_key}.devtest.txt"
        if not dev_path.is_file():
            skipped_langs.append(lang_key)
            continue
        mono_files.append(language_files[lang_key])
        dev_files.append(dev_path)
        if devtest_path.is_file():
            devtest_files.append(devtest_path)

    if skipped_langs:
        logger.warning(
            "Skipped %d TSV language(s) without matching <lang>.dev.txt in %s: %s",
            len(skipped_langs),
            flores_dir,
            ", ".join(skipped_langs),
        )

    if len(mono_files) < 2:
        raise ValueError(
            f"Need at least 2 languages matched between {corpus_path} and {flores_dir}, found {len(mono_files)}."
        )

    if len(devtest_files) != len(mono_files):
        logger.warning(
            "Only %d/%d languages have <lang>.devtest.txt; skipping final devtest evaluation.",
            len(devtest_files),
            len(mono_files),
        )
        devtest_files = []

    return mono_files, dev_files, devtest_files


def prepare_evolutionary_corpora(
    corpus_path: Path,
    flores_dir: Path,
    corpora_dir: Path,
    *,
    max_lines: int | None,
    max_bytes: int | None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Extract per-language TSV text files (reusing them if already built) and pair with FLORES-200."""
    if not flores_dir.exists():
        raise FileNotFoundError(f"FLORES-200 directory not found: {flores_dir}")

    corpora_dir.mkdir(parents=True, exist_ok=True)
    marker_path = corpora_dir / READY_MARKER_NAME

    if marker_path.is_file():
        existing_files = {p.stem: p for p in sorted(corpora_dir.glob("*.txt"))}
        if existing_files:
            logger.info(
                "Reusing %d existing per-language corpus files from %s",
                len(existing_files),
                corpora_dir,
            )
            return _pair_with_flores(existing_files, flores_dir, corpus_path)

    available_flores = {p.name[:-8] for p in flores_dir.glob("*.dev.txt")}
    pid = os.getpid()
    handles: dict[str, object] = {}
    tmp_files: dict[str, Path] = {}
    lang_bytes: dict[str, int] = {}
    skipped_unmatched: set[str] = set()

    logger.info(
        "Extracting per-language corpora into %s (max_bytes_per_lang=%s, max_bytes=%s, max_lines=%s)",
        corpora_dir,
        DEFAULT_EVO_MAX_BYTES_PER_LANG,
        max_bytes,
        max_lines,
    )

    try:
        for lang, text in iter_tsv_records(corpus_path, max_lines=max_lines, max_bytes=max_bytes):
            lang_key = slugify_language(lang)
            if lang_key not in available_flores:
                skipped_unmatched.add(lang_key)
                continue

            current_bytes = lang_bytes.get(lang_key, 0)
            if current_bytes >= DEFAULT_EVO_MAX_BYTES_PER_LANG:
                if len(lang_bytes) == len(available_flores) and all(
                    b >= DEFAULT_EVO_MAX_BYTES_PER_LANG for b in lang_bytes.values()
                ):
                    logger.info(
                        "All %d matched languages reached DEFAULT_EVO_MAX_BYTES_PER_LANG; stopping TSV scan early.",
                        len(lang_bytes),
                    )
                    break
                continue

            if lang_key not in handles:
                tmp_path = corpora_dir / f".{lang_key}.{pid}.tmp"
                tmp_files[lang_key] = tmp_path
                handles[lang_key] = tmp_path.open("w", encoding="utf-8")

            handle = handles[lang_key]
            handle.write(text)
            handle.write("\n")
            lang_bytes[lang_key] = current_bytes + len(text.encode("utf-8")) + 1
    finally:
        for handle in handles.values():
            handle.close()

    if not tmp_files:
        raise ValueError("No language data found in corpus for evolutionary training.")

    language_files: dict[str, Path] = {}
    for lang_key, tmp_path in tmp_files.items():
        final_path = corpora_dir / f"{lang_key}.txt"
        os.replace(tmp_path, final_path)
        language_files[lang_key] = final_path

    if skipped_unmatched:
        logger.warning(
            "Skipped %d TSV language(s) without matching <lang>.dev.txt in %s: %s",
            len(skipped_unmatched),
            flores_dir,
            ", ".join(sorted(skipped_unmatched)),
        )

    marker_payload = {
        "corpus": str(corpus_path),
        "flores_dir": str(flores_dir),
        "max_lines": max_lines,
        "max_bytes": max_bytes,
        "max_bytes_per_lang": DEFAULT_EVO_MAX_BYTES_PER_LANG,
        "languages": {k: lang_bytes[k] for k in sorted(lang_bytes)},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_marker = corpora_dir / f".ready.{pid}.tmp"
    tmp_marker.write_text(json.dumps(marker_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_marker, marker_path)

    return _pair_with_flores(language_files, flores_dir, corpus_path)


def prepare_parity_bpe_seed(seed_path: Path, output_dir: Path, special_tokens: list[str]) -> Path:
    """Convert a HuggingFace tokenizer.json or vocabulary.json into a clean seed vocabulary.json."""
    if not seed_path.is_file():
        raise FileNotFoundError(f"Parity-aware BPE seed file not found: {seed_path}")

    data = json.loads(seed_path.read_text(encoding="utf-8"))
    if isinstance(data.get("model"), dict) and "vocab" in data["model"]:
        raw_vocab = set(data["model"]["vocab"].keys())
    elif "vocabulary" in data and isinstance(data["vocabulary"], list):
        raw_vocab = set(data["vocabulary"])
    else:
        raise ValueError(f"Unsupported seed format in {seed_path}; expected tokenizer.json or vocabulary.json")

    special_set = set(special_tokens) | {"<UNK>"}
    cleaned_vocab = sorted(tok for tok in raw_vocab if tok not in special_set)

    clean_seed_path = output_dir / "parity_bpe_seed_clean.json"
    clean_seed_path.write_text(
        json.dumps({"vocabulary": cleaned_vocab}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Prepared clean parity-aware BPE seed (%d tokens) at %s", len(cleaned_vocab), clean_seed_path)
    return clean_seed_path


def format_tokenizer_id(tokenizer_type: str, evo_config: str | None = None) -> str:
    """Return canonical tokenizer identifier used in paths and configs."""
    if tokenizer_type == "evolutionary":
        if not evo_config:
            raise ValueError("evo_config is required when tokenizer_type='evolutionary'.")
        return f"evolutionary.{evo_config}"
    return tokenizer_type


def resolve_tokenizer_output_dir(
    output_prefix: Path,
    tokenizer_type: str,
    vocab_size: int,
    evo_config: str | None = None,
) -> Path:
    """Unified output directory: <prefix>.<tokenizer_id>.<vocab_size>."""
    tok_id = format_tokenizer_id(tokenizer_type, evo_config)
    return Path(f"{output_prefix}.{tok_id}.{vocab_size}").resolve()


def export_evolutionary_tokenizer_json(
    output_dir: Path,
    special_tokens: list[str],
) -> Path:
    """Create a minimal valid tokenizer.json (with added_tokens) from vocabulary.json."""
    vocab_path = output_dir / "vocabulary.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing vocabulary.json at {vocab_path}")

    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw_vocab = payload.get("vocabulary", [])
    if not isinstance(raw_vocab, list) or not raw_vocab:
        raise ValueError(f"Invalid or empty vocabulary in {vocab_path}")

    # Preserve order while ensuring special tokens are present
    ordered_tokens: list[str] = []
    seen: set[str] = set()
    for tok in list(raw_vocab) + list(special_tokens):
        if tok not in seen:
            seen.add(tok)
            ordered_tokens.append(tok)

    vocab_map = {tok: idx for idx, tok in enumerate(ordered_tokens)}
    unk_token = "<unk>" if "<unk>" in vocab_map else ordered_tokens[0]

    tok = Tokenizer(BPE(unk_token=unk_token, fuse_unk=False))
    tok.normalizer = Sequence([NFKC()])
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    # Write via tokenizers' native serializer, then guarantee added_tokens is present
    tok_json_path = output_dir / "tokenizer.json"
    tmp_path = output_dir / ".tokenizer.json.tmp"
    # Build via temporary vocab import or direct JSON schema with vocab + added_tokens
    added_tokens = [
        {
            "id": vocab_map[t],
            "content": t,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": t in {"<unk>", "<pad>", "<bos>", "<eos>", "<mask>"},
        }
        for t in special_tokens
        if t in vocab_map
    ]
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFKC"}]},
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": unk_token,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab_map,
            "merges": [],
        },
    }
    tmp_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, tok_json_path)
    return tok_json_path


def train_evolutionary(
    *,
    corpus_path: Path,
    flores_dir: Path,
    output_dir: Path,
    corpora_dir: Path,
    target_vocab_size: int,
    evo_config_name: str,
    parity_bpe_seed: Path | None,
    max_lines: int | None,
    max_bytes: int | None,
    submodule_dir: Path,
    special_tokens: list[str],
) -> int:
    """Train the UFAL evolutionary PathPiece tokenizer and return resulting vocabulary size."""
    if not submodule_dir.exists():
        raise FileNotFoundError(f"Evolutionary tokenizer submodule directory not found: {submodule_dir}")

    if str(submodule_dir) not in sys.path:
        sys.path.insert(0, str(submodule_dir))

    try:
        from evolutionary_training import train_evolutionary_tokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Could not import evolutionary_training from the evolutionary-tokenizer submodule."
        ) from exc

    preset = EVO_CONFIGS[evo_config_name]

    mono_files, dev_files, devtest_files = prepare_evolutionary_corpora(
        corpus_path,
        flores_dir,
        corpora_dir,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )
    logger.info(
        "Prepared %d paired languages (TSV mono + FLORES dev) for evolutionary training",
        len(mono_files),
    )

    # EvolutionaryTrainer reserves 256 byte-level chars + <UNK> (257 tokens), whereas HF tokenizers
    # reserve 5 special tokens (<unk>, <pad>, <bos>, <eos>, <mask>) inside target_vocab_size.
    # Subtract 4 so adding <pad>, <bos>, <eos>, <mask> downstream yields exact target_vocab_size.
    evo_vocab_size = target_vocab_size - 4
    if evo_vocab_size <= 260:
        raise ValueError(f"--vocab-size ({target_vocab_size}) is too small for byte-level evolutionary training.")

    population_size = 100
    parity_bpe_files: list[str] | None = None
    num_bpe_individuals = population_size
    if parity_bpe_seed is not None:
        clean_seed = prepare_parity_bpe_seed(parity_bpe_seed, output_dir, special_tokens)
        parity_bpe_files = [str(clean_seed)]
        num_bpe_individuals = population_size - 1

    mutation_count = max(1, evo_vocab_size // 400)

    train_evolutionary_tokenizer(
        monolingual_data_files=[str(p) for p in mono_files],
        parallel_data_files=[str(p) for p in dev_files],
        vocab_size=evo_vocab_size,
        generations=50,
        population_size=population_size,
        elite_size=20,
        mutation_rate=0.7,
        crossover_rate=0.7,
        fitness_weights={
            "compression": float(preset["compression"]),
            "unk_penalty": 0.0,
            "token_usage": 0.0,
            "cross_lingual_consistency": float(preset["cross_lingual_consistency"]),
            "tail_cost": float(preset["tail_cost"]),
            "diversity": 0.1,
        },
        tokenizer_type="pathpiece",
        test_corpus_files=[str(p) for p in devtest_files] if devtest_files else None,
        enabled_mutations={
            "replace_unused": True,
            "random_ngram": True,
            "adjust_costs": True,
        },
        mutation_count=mutation_count,
        parallel_bpe_init=True,
        ngram_max_length=12,
        ngram_top_k=300_000,
        ngram_per_language_fraction=float(preset["ngram_per_language_fraction"]),
        num_bpe_individuals=num_bpe_individuals,
        num_random_ngram_individuals=0,
        parity_bpe_files=parity_bpe_files,
        experiment_dir=str(output_dir),
        max_pretokens_per_file=500_000,
        cvar_k=int(preset["cvar_k"]),
    )

    vocabulary_path = output_dir / "vocabulary.json"
    if not vocabulary_path.exists():
        raise FileNotFoundError(f"Evolutionary training finished without vocabulary.json at {vocabulary_path}")

    data = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    vocabulary = data.get("vocabulary", [])
    if not isinstance(vocabulary, list) or not vocabulary:
        raise ValueError(f"Invalid or empty vocabulary in {vocabulary_path}")
    return len(vocabulary)


def build_bytelevel_bpe() -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.normalizer = Sequence([NFKC()])
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def build_bytelevel_wordpiece() -> Tokenizer:
    tokenizer = Tokenizer(WordPiece(unk_token="<unk>"))
    tokenizer.normalizer = Sequence([NFKC()])
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = DecoderSequence([
        Replace("##", ""),
        ByteLevelDecoder(),
    ])
    return tokenizer


def train_bpe(
    tokenizer: Tokenizer,
    corpus_path: Path,
    vocab_size: int,
    min_frequency: int,
    special_tokens: list[str],
    batch_size: int,
    max_lines: int | None,
    max_bytes: int | None,
) -> None:
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    iterator = batch_iterator(
        corpus_path, batch_size=batch_size, max_lines=max_lines, max_bytes=max_bytes
    )
    tokenizer.train_from_iterator(iterator, trainer=trainer)


def train_wordpiece(
    tokenizer: Tokenizer,
    corpus_path: Path,
    vocab_size: int,
    min_frequency: int,
    special_tokens: list[str],
    batch_size: int,
    max_lines: int | None,
    max_bytes: int | None,
) -> None:
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        continuing_subword_prefix="##",
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    iterator = batch_iterator(
        corpus_path, batch_size=batch_size, max_lines=max_lines, max_bytes=max_bytes
    )
    tokenizer.train_from_iterator(iterator, trainer=trainer)


def train_parity_aware_bpe(
    tokenizer: Tokenizer,
    corpus_path: Path,
    vocab_size: int,
    min_frequency: int,
    special_tokens: list[str],
    batch_size: int,
    max_lines: int | None,
    max_bytes: int | None,
    ratios_path: Path,
) -> None:
    corpus_ratios = load_ratios(ratios_path)
    languages = list(corpus_ratios.keys())
    ratios = list(corpus_ratios.values())

    logger.info("Parity-Aware BPE target sampling ratios: %s", corpus_ratios)

    initial_alphabet = ByteLevel.alphabet()
    num_merges = max(0, vocab_size - len(special_tokens) - len(initial_alphabet))

    train_iterators = [
        batch_iterator(
            corpus_path,
            batch_size=batch_size,
            max_lines=max_lines,
            max_bytes=max_bytes,
            target_lang=lang,
        )
        for lang in languages
    ]

    trainer = ParityBpeTrainer(
        num_merges=num_merges,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=initial_alphabet,
        show_progress=False,
    )
    trainer.train_from_iterator(tokenizer, train_iterators, ratio=ratios)


def add_hf_metadata(
    tokenizer: Tokenizer,
    output_dir: Path,
    *,
    corpus_path: Path,
    tokenizer_type: str,
    target_vocab_size: int,
    seed: int,
    max_bytes: int | None,
    max_lines: int | None,
    ratios_path: Path | None = None,
) -> None:
    config = {
        "tokenizer_class": tokenizer_type,
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "corpus": str(corpus_path),
        "ratios_file": str(ratios_path) if ratios_path else None,
        "max_bytes": max_bytes,
        "max_lines": max_lines,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def add_evolutionary_metadata(
    output_dir: Path,
    *,
    corpus_path: Path,
    flores_dir: Path,
    corpora_dir: Path,
    target_vocab_size: int,
    actual_vocab_size: int,
    evo_config_name: str,
    parity_bpe_seed: Path | None,
    seed: int,
    max_bytes: int | None,
    max_lines: int | None,
) -> None:
    config = {
        "tokenizer_class": "evolutionary",
        "evo_config": evo_config_name,
        "evo_preset": EVO_CONFIGS[evo_config_name],
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": actual_vocab_size,
        "corpus": str(corpus_path),
        "flores_dir": str(flores_dir),
        "evo_corpora_dir": str(corpora_dir),
        "parity_bpe_seed": str(parity_bpe_seed) if parity_bpe_seed else None,
        "max_bytes": max_bytes,
        "max_bytes_per_lang": DEFAULT_EVO_MAX_BYTES_PER_LANG,
        "max_lines": max_lines,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tokenizer from a TSV corpus (bytes\tlanguage\ttext)."
    )
    parser.add_argument("--corpus", type=Path, required=True, help="Input .tsv corpus file.")
    parser.add_argument(
        "--ratios",
        type=Path,
        default=None,
        help="Path to .ratios.json mapping language codes to proportions (required for parity_aware_bpe).",
    )
    parser.add_argument(
        "--tokenizer-type",
        choices=["bpe", "wordpiece", "parity_aware_bpe", "evolutionary"],
        default="bpe",
        help="Tokenizer family to train.",
    )
    parser.add_argument("--vocab-size", type=int, default=32768, help="Target vocabulary size.")
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUTPUT_PREFIX,
        help="Output prefix (<output-prefix>.<tokenizer-type>.<vocab-size>).",
    )
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum token frequency.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--special-tokens", nargs="*", default=DEFAULT_SPECIAL_TOKENS, help="Special tokens.")
    parser.add_argument("--batch-size", type=int, default=10_000, help="Lines yielded per batch.")
    parser.add_argument("--max-bytes", type=int, default=None, help="Optional max UTF-8 bytes to read globally.")
    parser.add_argument("--max-lines", type=int, default=None, help="Optional max lines to read.")

    # Evolutionary tokenizer options
    parser.add_argument(
        "--evo-config",
        choices=list(EVO_CONFIGS.keys()),
        default="q50_t20_p35",
        help="Pareto-optimal fitness preset for evolutionary training.",
    )
    parser.add_argument(
        "--flores-dir",
        type=Path,
        default=Path("data/flores"),
        help="Directory containing line-aligned <lang>.dev.txt and <lang>.devtest.txt files.",
    )
    parser.add_argument(
        "--evo-corpora-dir",
        type=Path,
        default=None,
        help="Shared directory for extracted per-language .txt corpora (default: <output-prefix-dir>/evolutionary_corpora).",
    )
    parser.add_argument(
        "--prepare-evo-corpora-only",
        action="store_true",
        help="Extract per-language corpora into --evo-corpora-dir and exit without training.",
    )
    parser.add_argument(
        "--parity-bpe-seed",
        type=Path,
        default=None,
        help="Optional path to a parity-aware BPE tokenizer.json or vocabulary.json to seed 1 individual.",
    )
    parser.add_argument(
        "--evolutionary-submodule-dir",
        type=Path,
        default=Path("evolutionary-tokenizer"),
        help="Path to the evolutionary-tokenizer submodule.",
    )
    args = parser.parse_args()

    if args.tokenizer_type == "parity_aware_bpe" and args.ratios is None:
        parser.error("--ratios is required when --tokenizer-type=parity_aware_bpe.")
    return args


def main() -> int:
    args = parse_args()
    corpus_path = args.corpus.resolve()
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")
    if args.vocab_size <= 0:
        raise ValueError("--vocab-size must be positive.")

    special_tokens = list(dict.fromkeys(args.special_tokens))
    tokenizer_type = args.tokenizer_type
    ratios_path = args.ratios.resolve() if args.ratios else None

    default_corpora_dir = args.output_prefix.resolve().parent / "evolutionary_corpora"
    corpora_dir = args.evo_corpora_dir.resolve() if args.evo_corpora_dir else default_corpora_dir

    if args.prepare_evo_corpora_only:
        flores_dir = args.flores_dir.resolve()
        mono_files, _, _ = prepare_evolutionary_corpora(
            corpus_path,
            flores_dir,
            corpora_dir,
            max_lines=args.max_lines,
            max_bytes=args.max_bytes,
        )
        logger.info("Per-language corpora ready (%d languages) at: %s", len(mono_files), corpora_dir)
        return 0

    output_dir = resolve_tokenizer_output_dir(
        args.output_prefix,
        tokenizer_type,
        args.vocab_size,
        evo_config=args.evo_config if tokenizer_type == "evolutionary" else None,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training %s tokenizer (vocab_size=%d, max_bytes=%s)", tokenizer_type, args.vocab_size, args.max_bytes)
    if ratios_path is not None and tokenizer_type != "parity_aware_bpe":
        logger.info("--ratios is ignored for --tokenizer-type=%s.", tokenizer_type)

    if tokenizer_type == "bpe":
        tokenizer = build_bytelevel_bpe()
        train_bpe(
            tokenizer, corpus_path, args.vocab_size, args.min_frequency,
            special_tokens, args.batch_size, args.max_lines, args.max_bytes,
        )
    elif tokenizer_type == "wordpiece":
        tokenizer = build_bytelevel_wordpiece()
        train_wordpiece(
            tokenizer, corpus_path, args.vocab_size, args.min_frequency,
            special_tokens, args.batch_size, args.max_lines, args.max_bytes,
        )
    elif tokenizer_type == "parity_aware_bpe":
        assert ratios_path is not None
        tokenizer = build_bytelevel_bpe()
        train_parity_aware_bpe(
            tokenizer, corpus_path, args.vocab_size, args.min_frequency,
            special_tokens, args.batch_size, args.max_lines, args.max_bytes,
            ratios_path=ratios_path,
        )
    elif tokenizer_type == "evolutionary":
        flores_dir = args.flores_dir.resolve()
        seed_path = args.parity_bpe_seed.resolve() if args.parity_bpe_seed else None
        actual_vocab_size = train_evolutionary(
            corpus_path=corpus_path,
            flores_dir=flores_dir,
            output_dir=output_dir,
            corpora_dir=corpora_dir,
            target_vocab_size=args.vocab_size,
            evo_config_name=args.evo_config,
            parity_bpe_seed=seed_path,
            max_lines=args.max_lines,
            max_bytes=args.max_bytes,
            submodule_dir=args.evolutionary_submodule_dir.resolve(),
            special_tokens=special_tokens,
        )
        add_evolutionary_metadata(
            output_dir,
            corpus_path=corpus_path,
            flores_dir=flores_dir,
            corpora_dir=corpora_dir,
            target_vocab_size=args.vocab_size,
            actual_vocab_size=actual_vocab_size,
            evo_config_name=args.evo_config,
            parity_bpe_seed=seed_path,
            seed=args.seed,
            max_bytes=args.max_bytes,
            max_lines=args.max_lines,
        )
        tok_json_path = export_evolutionary_tokenizer_json(output_dir, special_tokens)
        logger.info("Exported tokenizer.json for evolutionary tokenizer: %s", tok_json_path)
        logger.info("Saved evolutionary tokenizer artifacts under: %s", output_dir)
        logger.info("Target vocab size: %d | Actual vocab size (pre-special-tokens): %d", args.vocab_size, actual_vocab_size)
        return 0
    else:
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")

    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    add_hf_metadata(
        tokenizer,
        output_dir,
        corpus_path=corpus_path,
        tokenizer_type=tokenizer_type,
        target_vocab_size=args.vocab_size,
        seed=args.seed,
        max_bytes=args.max_bytes,
        max_lines=args.max_lines,
        ratios_path=ratios_path if tokenizer_type == "parity_aware_bpe" else None,
    )

    logger.info("Saved tokenizer: %s", tokenizer_path)
    logger.info("Target vocab size: %d | Actual vocab size: %d", args.vocab_size, tokenizer.get_vocab_size())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
