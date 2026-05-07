# Anonymous DRRO Training Release

This repository contains the minimal code needed to run the DRRO-GRPO training loop used in the submission. It intentionally excludes plotting scripts, experiment outputs, checkpoints, local path configuration, and non-core baselines.

## Contents

```text
.
├── drro_train/
│   ├── train_drro_grpo.py   # entrypoint
│   ├── drro_config.py       # CLI and VERL config composition
│   ├── drro_advantage.py    # DRRO/DRO reward-shaping and advantage patch
│   ├── drro_reward.py       # proxy/gold reward scoring manager
│   ├── drro_trainer.py      # VERL trainer extension and CSV logging
│   ├── drro_data.py         # HH-RLHF prompt preparation
│   └── drro_paths.py        # installed VERL config discovery
├── run_drro_lora.sh         # minimal launch script
└── requirements.txt
```

## Setup

Install dependencies in a fresh Python 3.10 environment. The exact PyTorch, vLLM, and FlashAttention builds should match your CUDA driver/runtime.

```bash
pip install -r requirements.txt
```

The code expects an installed public `verl` package and uses the package's trainer config directory at runtime.

## Dataset and models

Default assets are public Hugging Face resources:

- Dataset: `HuggingFaceH4/hh-rlhf`
- Policy: `Qwen/Qwen2.5-0.5B-Instruct`
- Proxy RM: `OpenAssistant/reward-model-deberta-v3-base`
- Gold/eval RM: `sileod/deberta-v3-large-tasksource-rlhf-reward-model`

The prompt template is fixed inside `drro_data.py`:

```text
\n\nHuman: {human_turn0}\n\nAssistant:
```

## Run DRRO-GRPO

A minimal two-GPU LoRA run:

```bash
export RAY_TMPDIR=/path/to/ray_tmp
export OUT_DIR=/path/to/output/drro_dynamic_soft
NUM_GPUS=2 REWARD_GPUS=0 bash run_drro_lora.sh
```

Useful overrides:

```bash
NUM_STEPS=300 \
BATCH_SIZE_PROMPTS=16 \
NUM_GENERATIONS=16 \
MAX_NEW_TOKENS=128 \
DYNAMIC_DELTA_COEFF=10 \
SOFT_ASSIGN_TAU=2.0 \
ASSIGN_MODE=soft \
bash run_drro_lora.sh
```

For fixed hard assignment:

```bash
ASSIGN_MODE=hard DYNAMIC_DELTA_COEFF=0 bash run_drro_lora.sh --fixed_delta 40
```

## Logged outputs

Each run writes to `OUT_DIR`:

- `config.json`: resolved VERL config
- `log.csv`: validation/training metrics, including proxy score, gold score, `kl_seq`, and `kl_per_token`
- `train_prompts.json`, `val_prompts.json`: deterministic prompt split
- checkpoints according to `--save_every`

The explicit KL coefficient in the policy loss is forced to zero. KL is logged only as a distance-to-reference diagnostic and plotting axis.

## Anonymization note

This release contains no experiment outputs, checkpoints, plotting scripts, local machine paths, Git history, or private tokens. Configure output and Ray temporary directories through environment variables such as `OUT_DIR` and `RAY_TMPDIR`.
