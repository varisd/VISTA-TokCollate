import os
from pathlib import Path

configfile: "configs/snakemake_fineweb2_natural.yaml"

VENV_ACTIVATE = config["venv_activate"]
DATA_DIR = config["data_dir"]
LOCAL_TMP_BASE = config["local_tmp_base"]
LANGUAGES_FILE = config["languages_file"]
FLORES_DIR = config["flores_dir"]
EVO_CORPORA_DIR = config["evo_corpora_dir"]
TOK_PREFIX = config["tokenizer_prefix"]
PACKED_DIR = config["packed_dir"]
CKPT_DIR = config["checkpoints_dir"]
LOGS_DIR = str(Path(config["logs_dir"]).resolve())
CORPUS_PREFIX = config["corpus_prefix"]

VOCAB_SIZES = [str(v) for v in config["vocab_sizes"]]
BASELINE_TOKENIZERS = config["baseline_tokenizers"]
EVO_CONFIGS = config["evo_configs"]

# Expand full list of tokenizer identifiers (e.g., "bpe", "parity_aware_bpe", "evolutionary.q50_t20_p35")
ALL_TOKENIZER_IDS = list(BASELINE_TOKENIZERS) + [
    f"evolutionary.{cfg}" for cfg in EVO_CONFIGS
]


# Helper to resolve the main output file produced by train_tokenizer.py
def tokenizer_artifact(tokenizer_id: str, vocab_size: str) -> str:
    return f"{TOK_PREFIX}.{tokenizer_id}.{vocab_size}/tokenizer.json"


# Helper to convert Slurm "D-HH:MM:SS" or "HH:MM:SS" into integer minutes for Snakemake's runtime resource
def to_minutes(time_str: str) -> int:
    days = 0
    if "-" in time_str:
        d_part, time_str = time_str.split("-", 1)
        days = int(d_part)
    parts = [int(x) for x in time_str.split(":")]
    return days * 1440 + parts[0] * 60 + parts[1]


def build_gpu_slurm_extra(cfg: dict) -> str:
    slurm_cfg = cfg.get("slurm", {})
    parts = ["--nice=500", "--signal=B:USR1@300"]
    excl = str(slurm_cfg.get("gpu_exclude", "") or "").strip()
    if excl and excl.lower() not in {"none", "null", "none assigned"}:
        parts.append(f"--exclude={excl}")
    return " ".join(parts)


# Ensure log directories exist before Slurm writes stdout/stderr
os.makedirs(LOGS_DIR, exist_ok=True)


# ==============================================================================
# Top-level target rules (run full pipeline or specific stages)
# ==============================================================================
rule all:
    input:
        expand(
            f"{CKPT_DIR}/350m_fineweb2_multi_{{tok}}_{{vocab}}/.done",
            tok=ALL_TOKENIZER_IDS,
            vocab=VOCAB_SIZES,
        )


rule all_baselines:
    input:
        expand(
            f"{CKPT_DIR}/350m_fineweb2_multi_{{tok}}_{{vocab}}/.done",
            tok=BASELINE_TOKENIZERS,
            vocab=VOCAB_SIZES,
        )


rule all_tokenizers:
    input:
        [
            tokenizer_artifact(tok, vocab)
            for tok in ALL_TOKENIZER_IDS
            for vocab in VOCAB_SIZES
        ]


rule all_packed:
    input:
        expand(
            f"{PACKED_DIR}/{CORPUS_PREFIX}.llm.{{split}}.{{tok}}.{{vocab}}.txt",
            split=["train", "valid"],
            tok=ALL_TOKENIZER_IDS,
            vocab=VOCAB_SIZES,
        )


# ==============================================================================
# Stage 1: Download raw corpora and FLORES-200 evaluation sets
# ==============================================================================
rule download_fineweb2:
    input:
        langs=LANGUAGES_FILE,
    output:
        tok_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.tok.tsv",
        llm_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.tsv",
        llm_ratios=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.ratios.json",
    params:
        venv=VENV_ACTIVATE,
        data_dir=DATA_DIR,
        tok_bytes=config["tok_target_bytes"],
        llm_bytes=config["llm_target_bytes"],
        alpha=config["ratio_alpha"],
    resources:
        job_name="dl_fineweb2",
        cpus_per_task=16,
        mem_mb=102400,  # 100G
        runtime=to_minutes("2:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/download_fineweb2.out",
        err=f"{LOGS_DIR}/download_fineweb2.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"
        mkdir -p "{params.data_dir}"
        LANG_LIST="$(cat "{input.langs}" | paste -sd ',' -),eng_Latn"

        python scripts/download_fineweb2_mix.py \
            --languages "$LANG_LIST" \
            --target-bytes {params.tok_bytes} \
            --natural-ratios \
            --ratio-alpha {params.alpha} \
            --output "{output.tok_tsv}"

        python scripts/download_fineweb2_mix.py \
            --languages "$LANG_LIST" \
            --target-bytes {params.llm_bytes} \
            --natural-ratios \
            --ratio-alpha {params.alpha} \
            --output "{output.llm_tsv}"
        """


rule download_flores:
    input:
        langs=LANGUAGES_FILE,
    output:
        sentinel=f"{FLORES_DIR}/.downloaded",
    params:
        venv=VENV_ACTIVATE,
        flores_dir=FLORES_DIR,
    resources:
        job_name="dl_flores",
        cpus_per_task=4,
        mem_mb=5120,  # 5G
        runtime=to_minutes("2:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/download_flores.out",
        err=f"{LOGS_DIR}/download_flores.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"
        mkdir -p "{params.flores_dir}"
        python scripts/download_flores.py \
            --languages "$(cat "{input.langs}" | paste -sd ',' -),eng_Latn" \
            --output-dir "{params.flores_dir}"
        touch "{output.sentinel}"
        """


# ==============================================================================
# Stage 2: Bounded-memory global shuffle & train/valid split
# ==============================================================================
rule shuffle_and_split:
    input:
        raw_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.{{corpus_kind}}.tsv",
    output:
        train_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.{{corpus_kind}}.train.tsv",
        valid_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.{{corpus_kind}}.valid.tsv",
    wildcard_constraints:
        corpus_kind="tok|llm",
    params:
        venv=VENV_ACTIVATE,
        buckets=config["shuffle_buckets"],
        tmp_base=LOCAL_TMP_BASE,
    resources:
        job_name="shuffle_{corpus_kind}",
        cpus_per_task=4,
        mem_mb=10240,  # 10G
        runtime=to_minutes("06:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/shuffle_{{corpus_kind}}.out",
        err=f"{LOGS_DIR}/shuffle_{{corpus_kind}}.err",
    shell:
        """
        set -euo pipefail
        LOCAL_TMP="{params.tmp_base}_${{SLURM_JOB_ID:-$$}}_{wildcards.corpus_kind}"
        mkdir -p "$LOCAL_TMP"
        trap 'rm -rf "$LOCAL_TMP"' EXIT

        . "{params.venv}"
        python scripts/shuffle_and_split_dataset.py \
            --input "{input.raw_tsv}" \
            --num-buckets {params.buckets} \
            --temp-dir "$LOCAL_TMP"
        """


# ==============================================================================
# Stage 3: Prepare shared per-language corpora for evolutionary tokenizers
# ==============================================================================
rule prepare_evo_corpora:
    input:
        llm_train=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.train.tsv",
        flores=f"{FLORES_DIR}/.downloaded",
    output:
        ready=f"{EVO_CORPORA_DIR}/.ready.json",
    params:
        venv=VENV_ACTIVATE,
        tok_prefix=TOK_PREFIX,
        batch_size=4096,
        evo_dir=EVO_CORPORA_DIR,
        flores_dir=FLORES_DIR,
    resources:
        job_name="prep_evo_corpora",
        cpus_per_task=8,
        mem_mb=51200,  # 50G
        runtime=to_minutes("4:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/prepare_evo_corpora.out",
        err=f"{LOGS_DIR}/prepare_evo_corpora.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"
        python scripts/train_tokenizer.py \
            --corpus "{input.llm_train}" \
            --output-prefix "{params.tok_prefix}" \
            --evo-corpora-dir "{params.evo_dir}" \
            --flores-dir "{params.flores_dir}" \
            --prepare-evo-corpora-only
        """


# ==============================================================================
# Stage 4: Train tokenizers (baseline HF families + evolutionary PathPiece)
# ==============================================================================
rule train_baseline_tokenizer:
    input:
        tok_train=f"{DATA_DIR}/{CORPUS_PREFIX}.tok.train.tsv",
        ratios=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.ratios.json",
    output:
        artifact=f"{TOK_PREFIX}.{{tokenizer_id}}.{{vocab_size}}/tokenizer.json",
    wildcard_constraints:
        tokenizer_id="|".join(BASELINE_TOKENIZERS),
        vocab_size="|".join(VOCAB_SIZES),
    params:
        venv=VENV_ACTIVATE,
        tok_prefix=TOK_PREFIX,
    resources:
        job_name="tok_{tokenizer_id}_{vocab_size}",
        cpus_per_task=8,
        mem_mb=51200,  # 50G
        runtime=to_minutes("12:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/toktrain_{{tokenizer_id}}_{{vocab_size}}.out",
        err=f"{LOGS_DIR}/toktrain_{{tokenizer_id}}_{{vocab_size}}.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"

        python scripts/train_tokenizer.py \
            --corpus "{input.tok_train}" \
            --tokenizer-type "{wildcards.tokenizer_id}" \
            --vocab-size "{wildcards.vocab_size}" \
            --ratios "{input.ratios}" \
            --output-prefix "{params.tok_prefix}"
        """


rule train_evolutionary_tokenizer:
    input:
        tok_train=f"{DATA_DIR}/{CORPUS_PREFIX}.tok.train.tsv",
        evo_ready=f"{EVO_CORPORA_DIR}/.ready.json",
        flores=f"{FLORES_DIR}/.downloaded",
        seed=(
            f"{TOK_PREFIX}.parity_aware_bpe.{{vocab_size}}/tokenizer.json"
            if config.get("seed_evo_with_parity_bpe", True)
            else []
        ),
    output:
        artifact=f"{TOK_PREFIX}.evolutionary.{{evo_config}}.{{vocab_size}}/tokenizer.json",
    wildcard_constraints:
        evo_config="|".join(EVO_CONFIGS),
        vocab_size="|".join(VOCAB_SIZES),
    params:
        venv=VENV_ACTIVATE,
        tok_prefix=TOK_PREFIX,
        flores_dir=FLORES_DIR,
        evo_dir=EVO_CORPORA_DIR,
        seed_with_parity=config.get("seed_evo_with_parity_bpe", True),
    resources:
        job_name="tok_evo.{evo_config}_{vocab_size}",
        cpus_per_task=8,
        mem_mb=51200,  # 50G
        runtime=to_minutes("5-00:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/toktrain_evolutionary_{{evo_config}}_{{vocab_size}}.out",
        err=f"{LOGS_DIR}/toktrain_evolutionary_{{evo_config}}_{{vocab_size}}.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"

        EXTRA_ARGS=()
        if [[ "{params.seed_with_parity}" == "True" && -f "{input.seed}" ]]; then
            EXTRA_ARGS+=(--parity-bpe-seed "{input.seed}")
        fi

        python scripts/train_tokenizer.py \
            --corpus "{input.tok_train}" \
            --tokenizer-type evolutionary \
            --evo-config "{wildcards.evo_config}" \
            --vocab-size "{wildcards.vocab_size}" \
            --flores-dir "{params.flores_dir}" \
            --evo-corpora-dir "{params.evo_dir}" \
            --output-prefix "{params.tok_prefix}" \
            "${{EXTRA_ARGS[@]}}"
        """


# ==============================================================================
# Stage 5: Tokenize and pack LLM train/valid datasets
# ==============================================================================
rule tokenize_and_pack:
    input:
        tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.{{split}}.tsv",
        tok=lambda wc: tokenizer_artifact(wc.tokenizer_id, wc.vocab_size),
    output:
        packed=f"{PACKED_DIR}/{CORPUS_PREFIX}.llm.{{split}}.{{tokenizer_id}}.{{vocab_size}}.txt",
    wildcard_constraints:
        split="train|valid",
        tokenizer_id="|".join(ALL_TOKENIZER_IDS),
        vocab_size="|".join(VOCAB_SIZES),
    params:
        venv=VENV_ACTIVATE,
        tok_prefix=TOK_PREFIX,
        batch_size=4096,
    resources:
        job_name="pack_{split}_{tokenizer_id}_{vocab_size}",
        cpus_per_task=16,
        mem_mb=20480,  # 20G
        runtime=to_minutes("72:00:00"),
        slurm_partition=config["slurm"]["cpu_partition"],
        slurm_extra="",
    log:
        out=f"{LOGS_DIR}/tokpack_{{split}}_{{tokenizer_id}}_{{vocab_size}}.out",
        err=f"{LOGS_DIR}/tokpack_{{split}}_{{tokenizer_id}}_{{vocab_size}}.err",
    shell:
        """
        set -euo pipefail
        . "{params.venv}"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        mkdir -p "$(dirname "{output.packed}")"

        python scripts/tokenize_and_pack.py \
            --input-tsv "{input.tsv}" \
            --tokenizer-prefix "{params.tok_prefix}" \
            --tokenizer-type "{wildcards.tokenizer_id}" \
            --tokenizer-vocabulary "{wildcards.vocab_size}" \
            --max-seq-len 1024 \
            --prepend-cls \
            --include-sep \
            --batch-size "{params.batch_size}" \
            --num-workers "{resources.cpus_per_task}" \
            --output "{output.packed}"
        """


# ==============================================================================
# Stage 6: 350M LLaMA Pretraining (2-GPU DDP)
# ==============================================================================
rule train_350m:
    input:
        train_file=f"{PACKED_DIR}/{CORPUS_PREFIX}.llm.train.{{tokenizer_id}}.{{vocab_size}}.txt",
        eval_file=f"{PACKED_DIR}/{CORPUS_PREFIX}.llm.valid.{{tokenizer_id}}.{{vocab_size}}.txt",
        valid_tsv=f"{DATA_DIR}/{CORPUS_PREFIX}.llm.valid.tsv",
        tok=lambda wc: tokenizer_artifact(wc.tokenizer_id, wc.vocab_size),
    output:
        done=f"{CKPT_DIR}/350m_fineweb2_multi_{{tokenizer_id}}_{{vocab_size}}/.done",
    wildcard_constraints:
        tokenizer_id="|".join(ALL_TOKENIZER_IDS),
        vocab_size="|".join(VOCAB_SIZES),
    params:
        venv=VENV_ACTIVATE,
        model_config=config["model_config"],
        num_gpus=config["num_gpus"],
        lr=config["lr"],
        beta1=config["beta1"],
        beta2=config["beta2"],
        batch_size=config["batch_size"],
        total_batch_size=config["total_batch_size"],
        num_epochs=config["num_epochs"],
        warmup_steps_ratio=config["warmup_steps_ratio"],
        weight_decay=config["weight_decay"],
        dtype=config["dtype"],
        eval_every=config["eval_every"],
        save_every=config.get("save_every", 1500),
        grad_clipping=config["grad_clipping"],
        max_length=config["max_length"],
        wandb_mode=config["wandb_mode"],
        ckpt_dir=CKPT_DIR,
    retries: 15
    resources:
        job_name="350m_{tokenizer_id}_{vocab_size}",
        cpus_per_task=16,
        mem_mb=32768,  # 32G
        runtime=to_minutes("1-00:00:00"),
        slurm_partition=config["slurm"]["gpu_partition"],
        constraint=config["slurm"]["gpu_constraint"],
        gpu=config["num_gpus"],
        slurm_extra=build_gpu_slurm_extra(config),
    log:
        out=f"{LOGS_DIR}/train_350m_{{tokenizer_id}}_{{vocab_size}}.out",
        err=f"{LOGS_DIR}/train_350m_{{tokenizer_id}}_{{vocab_size}}.err",
    shell:
        """
        exec >"{log.out}" 2>"{log.err}"
        set -euo pipefail
        . "{params.venv}"

        RUN_NAME="350m_fineweb2_multi_{wildcards.tokenizer_id}_{wildcards.vocab_size}"
        SAVE_DIR="{params.ckpt_dir}/$RUN_NAME"
        MANIFEST_FILE="{params.ckpt_dir}/verified_resume_manifest.json"
        SAVE_EVERY_VAL="{params.save_every}"
        mkdir -p "$SAVE_DIR"

        export MASTER_PORT=$((10000 + ${{SLURM_JOB_ID:-$$}} % 50000))
        export OMP_NUM_THREADS=4
        export NCCL_TIMEOUT=1800
        export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export WANDB_MODE="{params.wandb_mode}"
        export NCCL_P2P_DISABLE=1
        export NCCL_IB_DISABLE=1

        # Detect smallest assigned GPU VRAM (in MiB) and pick batch_size dynamically
        DEFAULT_BATCH_SIZE="{params.batch_size}"
        BATCH_SIZE_VAL="$DEFAULT_BATCH_SIZE"
        MIN_VRAM_MIB=""

        if command -v nvidia-smi >/dev/null 2>&1; then
            MIN_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+(\.[0-9]+)?$' | sort -n | head -n 1 | cut -d. -f1 || true)"
        fi

        if [[ -z "$MIN_VRAM_MIB" ]]; then
            MIN_VRAM_MIB="$(python - <<'PY' 2>/dev/null || true
import torch
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    print(int(min(p.total_memory for p in props) // (1024 * 1024)))
PY
)"
        fi

        if [[ -n "$MIN_VRAM_MIB" ]]; then
            if (( MIN_VRAM_MIB >= 70000 )); then
                BATCH_SIZE_VAL="32"
            elif (( MIN_VRAM_MIB >= 38000 )); then
                BATCH_SIZE_VAL="16"
            else
                BATCH_SIZE_VAL="$DEFAULT_BATCH_SIZE"
            fi
            printf '[vram] Detected min GPU memory: %s MiB -> using batch_size=%s
' "$MIN_VRAM_MIB" "$BATCH_SIZE_VAL"
        else
            printf '[vram] Could not detect GPU memory; falling back to batch_size=%s
' "$BATCH_SIZE_VAL"
        fi

        EVAL_BYTES=$(awk -F'\011' 'NR>1 && $1 ~ /^[0-9]+$/ {{s+=$1}} END {{print s+0}}' "{input.valid_tsv}")

        # 1. Resolve latest safe checkpoint via script (with version-sorted directory fallback)
        RESUME_CKPT=""
        if [[ -f "$MANIFEST_FILE" && -f "scripts/verify_and_prepare_resume.py" ]]; then
            RESUME_CKPT="$(python scripts/verify_and_prepare_resume.py --ckpt-dir "{params.ckpt_dir}" --manifest-out "$MANIFEST_FILE" --print-latest-ckpt "$RUN_NAME" 2>/dev/null || true)"
        fi

        if [[ -z "$RESUME_CKPT" && -d "$SAVE_DIR" ]]; then
            while IFS= read -r cand; do
                if [[ -d "$cand" ]] && find "$cand" -type f -size +0c 2>/dev/null | grep -q .; then
                    RESUME_CKPT="$cand"
                elif [[ -f "$cand" && -s "$cand" ]]; then
                    RESUME_CKPT="$cand"
                fi
            done < <(
                find "$SAVE_DIR" -maxdepth 1 \( -name "model_*" -o -name "checkpoint_*" -o -name "ckpt_*" \) 2>/dev/null | sort -V || true
            )
        fi

        # 2. Build optional CLI flags based on what torchrun_main.py supports
        TORCHRUN_HELP="$(python torchrun_main.py --help 2>&1 || true)"
        EXTRA_ARGS=()

        if [[ -n "$RESUME_CKPT" ]]; then
            if grep -q -- "--continue_from" <<<"$TORCHRUN_HELP"; then
                echo "[resume] Resuming $RUN_NAME from: $RESUME_CKPT"
                EXTRA_ARGS+=(--continue_from "$RESUME_CKPT")
            else
                echo "[resume] WARNING: Found $RESUME_CKPT, but --continue_from is not supported; starting fresh."
            fi
        else
            echo "[resume] No checkpoint found for $RUN_NAME; starting fresh."
        fi

        if grep -q -- "--save_every" <<<"$TORCHRUN_HELP"; then
            EXTRA_ARGS+=(--save_every "$SAVE_EVERY_VAL")
        fi

        # 3. Strict GPU check: fail immediately instead of falling back to fewer GPUs or CPU
        REQUESTED_GPUS={params.num_gpus}
        AVAIL_GPUS=0
        if command -v nvidia-smi >/dev/null 2>&1; then
            AVAIL_GPUS="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
        fi
        if [[ "${{AVAIL_GPUS:-0}}" -le 0 ]]; then
            AVAIL_GPUS="$(python - <<'PY' 2>/dev/null || echo 0
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)"
        fi

        if ! [[ "${{AVAIL_GPUS:-0}}" =~ ^[0-9]+$ ]] || (( AVAIL_GPUS < REQUESTED_GPUS )); then
            echo "ERROR: Requested $REQUESTED_GPUS GPUs for $RUN_NAME, but only ${{AVAIL_GPUS:-0}} CUDA GPU(s) are available." >&2
            echo "Failing to avoid CPU or partial-GPU training." >&2
            exit 1
        fi

        # Launch distributed training
        python -m torch.distributed.run \
            --nproc_per_node "$REQUESTED_GPUS" \
            --master_port "$MASTER_PORT" \
            torchrun_main.py \
            --model_config "{params.model_config}" \
            --lr {params.lr} \
            --beta1 {params.beta1} \
            --beta2 {params.beta2} \
            --batch_size "$BATCH_SIZE_VAL" \
            --total_batch_size {params.total_batch_size} \
            --num_epochs {params.num_epochs} \
            --warmup_steps_ratio {params.warmup_steps_ratio} \
            --weight_decay {params.weight_decay} \
            --dtype {params.dtype} \
            --eval_every {params.eval_every} \
            --optimizer adam \
            --grad_clipping {params.grad_clipping} \
            --max_length {params.max_length} \
            --workers 2 \
            --run_name "$RUN_NAME" \
            --save_dir "$SAVE_DIR" \
            --dataset_name fineweb_eng \
            --monolingual-dataset fineweb_eng \
            --tokenizer_path "{input.tok}" \
            --tokenizer_type "{wildcards.tokenizer_id}" \
            --tokenizer_vocabulary "{wildcards.vocab_size}" \
            --train_file "{input.train_file}" \
            --eval_file "{input.eval_file}" \
            --eval_bytes "$EVAL_BYTES" \
            ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}

        touch "{output.done}"
        """
