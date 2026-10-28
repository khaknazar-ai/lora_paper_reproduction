# QLoRA reasoning distillation reproduction

Code for preparing GSM8K supervised fine-tuning data and training a small causal language model with QLoRA using answer-only or rationale supervision.

## Scope and limits

This export contains data-preparation and training code. It omits tests, evaluation and benchmark code, experiment reports, prediction files, datasets, model weights, and adapters. It therefore makes no performance claim and is not a complete evaluation release. No dataset or model weights are bundled; the scripts fetch the dataset and base model named in the configs when run. Check their terms before use.

The checked-in configs use Qwen2.5-1.5B-Instruct, 4-bit NF4, and LoRA rank 8. Actual hardware needs depend on the model, sequence length, and installed CUDA/PyTorch/bitsandbytes combination. A 6 GB GPU was used in the original local setup, but this export has not been tested on a clean machine.

## Setup and run

The launch scripts use Windows PowerShell. Use Python 3.11 and a CUDA-enabled PyTorch build compatible with your machine. The source lock referenced a local Torch 2.5.1+cu121 wheel; that wheel and its machine-specific path are not included. Install PyTorch using the [official selector](https://pytorch.org/get-started/locally/), then install the remaining pinned dependencies:

```powershell
py -3.11 -m venv .venv-p2-qlora
.\.venv-p2-qlora\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item scripts/env.example.ps1 scripts/env.ps1
```

Edit `scripts/env.ps1` if you want a different Hugging Face cache location. Then run:

```powershell
.\scripts\run_build_gsm8k_splits.ps1
.\scripts\run_build_answer_only_sft.ps1
.\scripts\run_build_rationale_sft.ps1
.\scripts\run_train_answer_only_qlora_controlled.ps1
.\scripts\run_train_rationale_qlora_controlled.ps1
```

Dataset and training settings are in `configs/`. The scripts write generated data, adapters, logs, and reports locally at the paths configured there. Those artifacts are excluded from this export. No evaluation entrypoint or result table is included. Data, adapters, logs, and training reports are written to the configured local paths; this export produces no benchmark result.

## Third-party projects

Runtime dependencies are listed in `requirements.txt`. The code uses [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [Datasets](https://github.com/huggingface/datasets), [Accelerate](https://github.com/huggingface/accelerate), [PyYAML](https://github.com/yaml/pyyaml), and [tqdm](https://github.com/tqdm/tqdm). The dataset source is the [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k).

## License

No project license file was present in the source checkout, so this export does not assign one. Confirm the intended code license before making the repository public.
