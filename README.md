# Triloom PsiAlign

[![CI](https://github.com/Fadimarayati/triloom-psialign/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadimarayati/triloom-psialign/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![HF Model](https://img.shields.io/badge/🤗%20Model-triloom--psialign--grpo-yellow.svg)](https://huggingface.co/fadimarayati/triloom-psialign-grpo)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-triloom--psialign--dataset-orange.svg)](https://huggingface.co/datasets/fadimarayati/triloom-psialign-dataset)
[![HF Space](https://img.shields.io/badge/🤗%20Space-triloom--psialign--demo-blueviolet.svg)](https://huggingface.co/spaces/fadimarayati/triloom-psialign-demo)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fadimarayati/triloom-psialign/blob/main/notebooks/psialign_quickstart.ipynb)

**Physics-Verified Post-Training (RLVR / GRPO & DPO) of HuggingFace Codon-Conditioned RNA Language Models Under $N^1$-Methylpseudouridine ($\text{m}^1\Psi$) Thermodynamics**

*Developed by [Triloom Bio LLC](https://github.com/Fadimarayati)* · **Hugging Face:** [Model (`safetensors`)](https://huggingface.co/fadimarayati/triloom-psialign-grpo) · [Parquet Dataset](https://huggingface.co/datasets/fadimarayati/triloom-psialign-dataset) · [Interactive Space](https://huggingface.co/spaces/fadimarayati/triloom-psialign-demo)

![Triloom PsiAlign RLVR & ONNX Diagnostics](benchmarks/psialign_rlvr_diagnostics.svg)

---

## Why Post-Training (RLVR) Is Needed for Therapeutic mRNA Language Models

Maximum-likelihood codon and RNA language models (`CodonBERT`, `CodonTransformer`, `RNA-FM`, `RiNALMo`) optimize host sequence likelihood—not therapeutic $\text{m}^1\Psi$ mRNA biophysics. When deployed on real IVT transcripts, MLE checkpoints routinely:

1. **Collapse the 5' UTR–Kozak–`AUG` Junction Under $\text{m}^1\Psi$:** Modified uridine strengthens stacking by $-0.36$ to $-0.56\text{ kcal/mol}$ per step, snapping marginally open start codons shut.
2. **Emit Manufacturing & Translational Hazards:** Slippery $\text{m}^1\Psi_{4+}$ (`UUUU`) $+1$ frameshift runs (Mulroney et al., *Nature* 2024) and internal Type IIS linearization sites (`BspQI`/`SapI`, `BsaI`, `BsmBI`, `NotI`).

**Triloom PsiAlign** (`psialign`) replaces heuristics with an end-to-end **HuggingFace + PyTorch RLVR post-training stack**: a custom `PreTrainedModel` (`RoPE` + `GQA` + `SwiGLU` + exact synonymous logit masking), **`peft` LoRA / DoRA** adapters, **critic-free GRPO** (DeepSeek-R1 style with unbiased Schulman $k_3$ KL regularization) and **DPO** trainers, **`datasets` Parquet** export, **`safetensors`** Hub serialization, **ONNX Runtime FP32 / Dynamic INT8** profiling, and a ready-to-deploy **Gradio HuggingFace Space**.

---

## Live Held-Out Test Evaluation (4 Unseen Targets, Including Cross-UTR Generalization)

Running `psialign benchmark --out-dir benchmarks --sft-steps 36 --dpo-epochs 12 --grpo-steps 28 --group-size 8 --seed 2026` evaluates an MLE human-CAI baseline (`SFT Base`, 810,880 params) against **PEFT LoRA** post-trained checkpoints (**77,824 trainable params = 8.76%**) across held-out Human EPO, Serotransferrin, FGF21, and cross-UTR GFP targets:

| Policy | Trainable Params | Verifier Reward | $\text{m}^1\Psi$ Kozak $P_{\text{unpaired}}$ | $\text{m}^1\Psi$ `AUG` $P_{\text{unpaired}}$ | $\text{m}^1\Psi$ $\Delta G_{\text{ens}}$ (kcal/mol) | Human `CAI` | Hard IVT Gate Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT Base (MLE)** | 810,880 (100%) | 2.498 | 68.7% | 49.2% | -50.85 | 0.947 | 50% |
| **DPO + LoRA** | 77,824 (8.76%) | 2.629 | 69.8% | 53.7% | -49.83 | 0.830 | 75% |
| **GRPO + LoRA (RLVR)** | **77,824 (8.76%)** | **3.342 (+33.8%)** | **72.8%** | **81.0% (+31.8 pp)** | **-54.11** | **0.973** | **100%** |

* **Zero Translation Errors:** Synonymous logit masking guarantees **100.0% protein-identical CDS outputs** across every exploration rollout, preference pair, and inference sample.
* **Zero Manufacturing Hazards:** GRPO eliminates every slippery `UUUU` frameshift run and Type IIS restriction collision seen in the SFT baseline (`50% -> 100%` hard-gate pass rate) while simultaneously opening the `AUG` start codon by **+31.8 percentage points** and deepening full-transcript $\text{m}^1\Psi$ stability by **`-3.26 kcal/mol`**.

---

## Production Inference Parity & Quantization (`torch.export` ONNX + ONNX Runtime)

After merging PEFT LoRA weights (`merge_and_unload()`, verified to `< 1e-5` logit parity), `psialign` exports via modern PyTorch 2.x dynamo ONNX with dynamic `(batch, seq_len)` shapes and profiles CPU throughput (`batch=4, seq_len=80`):

| Backend | Mean Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Max $\|\Delta\text{logits}\|_\infty$ | Artifact Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch Eager (FP32 CPU)** | 2.528 | 2.921 | 126,598 | `0.0` | 3.093 |
| **ONNX Runtime (FP32 CPU)** | **1.834 (1.38x)** | **2.215** | **174,515** | **`9.54e-07`** | 3.851 |
| **ONNX Runtime (Dynamic INT8)** | 2.043 | 2.352 | 156,598 | `0.01765` | **1.483 (2.6x smaller)** |

---

## ML Systems & HuggingFace Ecosystem Architecture

* **Native `transformers` Model Authoring (`configuration_psialign.py`, `modeling_psialign.py`):**
  * `PsiAlignConfig(PretrainedConfig)` and `PsiAlignForCodonDesign(PreTrainedModel, GenerationMixin)` registered with `AutoConfig` & `AutoModelForCausalLM`.
  * Modern decoder blocks: **RMSNorm**, **RoPE**, **Grouped-Query Attention** via fused `F.scaled_dot_product_attention` (SDPA), and **SwiGLU** MLPs.
* **PEFT LoRA & DoRA + External Hub Backbones (`hf_adapters.py`):**
  * Supports both `LoraConfig(use_dora=False)` and weight-decomposed `DoRA` (`use_dora=True`) across all 7 attention/MLP linear projections, plus `load_external_hf_backbone_with_peft()` for external Hub RNA/codon LMs (`RNA-FM`, `RiNALMo`, `CodonTransformer`).
* **RLVR / GRPO & DPO Post-Training (`trainers.py`, `verifiers.py`):**
  * Critic-free group-relative advantages, PPO-clipped policy ratio, unbiased non-negative Schulman $k_3$ KL penalty against frozen $\pi_{\text{ref}}$, `accelerate.Accelerator` support, and closed-form Rafailov DPO over verifier-ranked preference pairs (`94` pairs saved in `benchmarks/hf_dataset/`).
* **HuggingFace Datasets, Hub Packaging & Gradio Space (`dataset_builder.py`, `hub_export.py`, `app_space.py`):**
  * Exports SHA-256-verified `.parquet` splits + YAML **Dataset Card** (`benchmarks/hf_dataset/README.md`), `safetensors` merged + adapter checkpoints + YAML **Model Card** (`benchmarks/MODEL_CARD.md`), `psialign push-hub` CLI, and a Gradio app (`app_space.py`).

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### Command-Line Interface (`psialign`)

```bash
# Run full SFT -> DPO-LoRA -> GRPO-LoRA benchmark, Parquet dataset & ONNX Runtime profiler
psialign benchmark --out-dir benchmarks --sft-steps 36 --dpo-epochs 12 --grpo-steps 28 --group-size 8

# Run with DoRA (Weight-Decomposed Low-Rank Adaptation)
psialign benchmark --use-dora --out-dir benchmarks_dora

# Export curated prompts as a HuggingFace Datasets Parquet bundle
psialign build-dataset --out-dir benchmarks/hf_dataset

# Publish merged safetensors checkpoint or Parquet dataset directly to HuggingFace Hub
psialign push-hub checkpoints/hf_bundle/merged_safetensors TriloomBio/triloom-psialign-grpo --repo-type model
psialign push-hub benchmarks/hf_dataset TriloomBio/triloom-psialign-dataset --repo-type dataset

# Launch the interactive HuggingFace Spaces (Gradio) demo locally
pip install -e ".[space]"
python app_space.py
```

---

## Repository Structure

```text
src/triloom_psialign/
  configuration_psialign.py  AutoConfig-registered PretrainedConfig (RoPE, GQA, SwiGLU)
  tokenization_psialign.py   64-codon + 20-AA vocabulary & exact synonymous logit masking
  modeling_psialign.py       AutoModelForCausalLM PreTrainedModel + batched synonymous rollout
  hf_adapters.py             PEFT LoRA/DoRA attachment & external HF Hub RNA-LM loader
  verifiers.py               Exact span-bounded m1Psi McCaskill & hard IVT gate verifier
  trainers.py                Accelerate SFT baseline, DPO-PEFT, and critic-free GRPO (RLVR)
  dataset_builder.py         Curated prompts + HuggingFace Datasets Parquet & Dataset Card
  inference_bench.py         PyTorch 2.x dynamo ONNX export, INT8 quantization & latency bench
  hub_export.py              safetensors adapter/merged exporter, Model Card & HfApi uploader
  plotting.py                Two-panel SVG RLVR trajectory & held-out comparison renderer
  cli.py                     `psialign` CLI (benchmark, build-dataset, push-hub)
app_space.py                 Gradio interactive HuggingFace Spaces demo
docs/methodology.md          Derivations of synonymous masking, GRPO k3-KL, DPO & m1Psi physics
notebooks/                   Executed Google Colab quickstart (`psialign_quickstart.ipynb`)
benchmarks/                  Executed JSON report, leaderboard, Model Card, Parquet dataset & SVG
tests/test_psialign.py       AutoModel/safetensors, PEFT LoRA/DoRA, GRPO/DPO, Parquet, ONNX & notebook tests
```

## License

MIT License — Copyright (c) 2026 Triloom Bio LLC / Bahjat Fadi Marayati, Ph.D.
