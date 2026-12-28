# Rationales vs. answers only: a small QLoRA fine-tuning study

Does it help a small language model to learn from worked solutions instead of final answers? This project trains two QLoRA adapters for Qwen2.5-1.5B-Instruct on GSM8K maths problems with the same data size and training budget, and compares them with the untuned model.

## Results

200 problems per row. "Strict" requires the correct answer in the required format. "Lenient" ignores the format.

| Split | Model | Strict | Lenient | Valid format |
|---|---|---:|---:|---:|
| Validation | Untuned base model | 4.0% | **69.0%** | 26.5% |
| Validation | Adapter trained on answers only | 10.5% | 10.5% | 100% |
| Validation | Adapter trained on worked solutions | **55.0%** | 55.0% | 100% |
| Test (run once) | Adapter trained on worked solutions | 40.5% | 40.5% | 99.5% |

**What this shows**

- With the same budget, training on worked solutions beats training on answers only.
- The gain over the base model comes from the answer format. When format is ignored, the base model is more accurate than either adapter.

## Why did the base model miss the format?

A follow-up ran the base model again in Ollama with two settings changed. "Correct" ignores the format and counts correct answers that the scorer misread.

| Base model | Repetition penalty | Valid format (val / test) | Correct (val / test) |
|---|---|---:|---:|
| 4-bit (Q4_0) | 1.1 (model default) | 9.5% / 7.0% | 66.5% / 56.5% |
| 4-bit (Q4_0) | none | 93.5% / 94.5% | 48.0% / 45.0% |
| fp16 | 1.1 (model default) | 95.5% / 93.0% | 59.0% / 49.0% |
| fp16 | none | 99.5% / 99.5% | 59.0% / 50.0% |

The format broke down only when 4-bit compression and the default repetition penalty were combined. Without the penalty, the 4-bit base model follows the format, and its accuracy is not significantly different from the adapter's.

**Limits:** one small model, one dataset, one training seed, 200 problems per split. The follow-up used a different 4-bit format (Q4_0) from the original runs (NF4), and the adapter was not run without the penalty.

## Setup

| | |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct, 4-bit NF4 |
| Adapter | LoRA, rank 8, alpha 16, 9.2M trainable parameters (about 0.6%) |
| Training | 2,000 examples, 250 steps, gradient accumulation 8 |
| Hardware | One 6 GB GPU, peak 3.2 GB for the worked-solution run |

## Run it

Windows PowerShell, Python 3.11, and a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/):

```powershell
py -3.11 -m venv .venv-p2-qlora
.\.venv-p2-qlora\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item scripts/env.example.ps1 scripts/env.ps1

.\scripts\run_build_gsm8k_splits.ps1
.\scripts\run_build_answer_only_sft.ps1
.\scripts\run_build_rationale_sft.ps1
.\scripts\run_train_answer_only_qlora_controlled.ps1
.\scripts\run_train_rationale_qlora_controlled.ps1
```

Settings are in `configs/`. The scripts download the dataset and the base model; check their terms first.

## What is in this repository

- `src/data`: dataset splits and training examples
- `src/training`: QLoRA training
- `src/evaluation/parser.py`: the answer parser used for scoring

The evaluation script, the predictions and the trained adapters are not included, so the table above cannot be reproduced from this repository alone. This public version has not been tested on a clean machine.

## Authorship

Developed with AI coding tools.
