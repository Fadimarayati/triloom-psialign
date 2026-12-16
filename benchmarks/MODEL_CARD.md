---
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- biology
- mrna
- rna
- grpo
- dpo
- rlvr
- peft
- lora
- safetensors
- triloom-bio
---

# Triloom PsiAlign — Physics-Verified m¹Ψ mRNA Codon Policy

Post-trained RoPE + GQA + SwiGLU codon-conditioned RNA transformer aligned via
**RLVR (GRPO)** and **DPO** with PEFT LoRA adapters against an exact
$N^1$-methylpseudouridine ($\text{m}^1\Psi$) McCaskill partition-function and IVT manufacturing verifier.

## Held-Out Test Evaluation

| Policy | Verifier Reward | m¹Ψ Kozak P(unpaired) | m¹Ψ AUG P(unpaired) | m¹Ψ ΔG_ens (kcal/mol) | Human CAI | IVT Gate Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT Base (MLE)** | 2.498 | 68.7% | 49.2% | -50.85 | 0.947 | 50% |
| **DPO + LoRA** | 2.629 | 69.8% | 53.7% | -49.83 | 0.830 | 75% |
| **GRPO + LoRA (RLVR)** | 3.342 | 72.8% | 81.0% | -54.11 | 0.973 | 100% |

## Production Inference Profiling (ONNX Runtime vs. PyTorch)

| Backend | Mean Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Max |Δlogits| | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch Eager (FP32 CPU) | 2.528 | 2.921 | 126597.5 | 0.0 | 3.093 |
| ONNX Runtime (FP32 CPU) | 1.834 | 2.215 | 174515.2 | 9.54e-07 | 3.851 |
| ONNX Runtime (Dynamic INT8) | 2.043 | 2.352 | 156597.8 | 0.01765 | 1.483 |

## Loading With `transformers` + `safetensors`

```python
from triloom_psialign import PsiAlignForCodonDesign, PsiAlignTokenizer, generate_synonymous_batch

model = PsiAlignForCodonDesign.from_pretrained("path/to/merged_safetensors")
tokenizer = PsiAlignTokenizer.from_pretrained("path/to/merged_safetensors")
rollout = generate_synonymous_batch(model, tokenizer, "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSR", num_samples=4)
print(rollout.cds_sequences[0])
```
