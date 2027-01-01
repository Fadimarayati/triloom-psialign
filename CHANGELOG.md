# Changelog

All notable changes to **Triloom PsiAlign** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2027-01-01

### Added
- Added live-executed Google Colab quickstart notebook at `notebooks/psialign_quickstart.ipynb` demonstrating live Hugging Face Hub loading (`fadimarayati/triloom-psialign-grpo`), synonymous-constrained $\text{m}^1\Psi$ generation & physics verification, PyTorch 2.x dynamo ONNX export & ONNX Runtime FP32/INT8 parity profiling, and Parquet dataset inspection (`fadimarayati/triloom-psialign-dataset`).
- Added `Open in Colab` badge to `README.md`, synchronized the Hugging Face Model Card (`fadimarayati/triloom-psialign-grpo`, tag `v0.2.2`), and updated the live interactive Static Space (`fadimarayati/triloom-psialign-demo`) with a Colab quickstart link and `v0.2.2` badge.
- Added automated notebook schema, executed-output, and AST syntax validation test in `tests/test_psialign.py`.

## [0.2.1] - 2026-12-21

### Added
- Published live Hugging Face Hub artifacts and cross-linked directly in `README.md`:
  - **Model (`safetensors` + PEFT LoRA):** [`fadimarayati/triloom-psialign-grpo`](https://huggingface.co/fadimarayati/triloom-psialign-grpo)
  - **Parquet Dataset (prompts + 94 verified DPO pairs):** [`fadimarayati/triloom-psialign-dataset`](https://huggingface.co/datasets/fadimarayati/triloom-psialign-dataset)
  - **Interactive Explorer Space:** [`fadimarayati/triloom-psialign-demo`](https://huggingface.co/spaces/fadimarayati/triloom-psialign-demo)
- Added academic `CITATION.cff`, semantic `CHANGELOG.md`, and top-level CI, MIT, Python 3.10+, and Hugging Face Hub README badges.

### Fixed
- Eliminated `float32` catastrophic cancellation near `r = 0` in `compute_k3_kl_penalty` by using numerically stable `(torch.expm1(r) - r).clamp(min=0.0)`.

## [0.2.0] - 2026-12-16

### Added
- Custom `AutoConfig` / `AutoModelForCausalLM` RoPE + GQA + SwiGLU codon-conditioned RNA transformer (`PsiAlignForCodonDesign`) with exact synonymous logit masking guaranteeing 100% protein-identical decoding.
- PEFT LoRA and DoRA post-training trainers (`trainers.py`) implementing critic-free GRPO (RLVR) with unbiased Schulman $k_3$ KL regularization and closed-form Rafailov DPO against an exact span-bounded $\text{m}^1\Psi$ McCaskill & hard IVT gate verifier (`verifiers.py`).
- Modern PyTorch 2.x dynamo ONNX export + ONNX Runtime FP32 & Dynamic INT8 latency/parity profiler (`inference_bench.py`, `1.38x` FP32 speedup at `max |Δlogits| = 9.54e-7`, `2.6x` smaller INT8 footprint).
- Multi-split Hugging Face `datasets` Parquet builder (`dataset_builder.py`), `safetensors` Hub exporter (`hub_export.py`), Gradio Space app (`app_space.py`), two-panel SVG diagnostics, and passing GitHub Actions CI.
