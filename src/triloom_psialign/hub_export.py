"""HuggingFace Hub safetensors serialization, Model Card generation & push helper."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Optional

from peft import PeftModel

from .modeling_psialign import PsiAlignForCodonDesign
from .tokenization_psialign import PsiAlignTokenizer
from .trainers import PolicyEvalSummary


def save_hf_checkpoint_bundle(
    peft_model: PeftModel,
    tokenizer: PsiAlignTokenizer,
    out_dir: str | Path,
    eval_table: Dict[str, PolicyEvalSummary],
    inference_report: Optional[Dict[str, object]] = None,
) -> Dict[str, str]:
    """Save PEFT LoRA adapters, merged ``safetensors`` model, tokenizer, and HF Model Card."""
    root = Path(out_dir)
    adapter_dir = root / "peft_adapter"
    merged_dir = root / "merged_safetensors"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save PEFT adapter weights (adapter_model.safetensors + adapter_config.json)
    peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)

    # 2. Merge LoRA/DoRA weights cleanly into base PreTrainedModel and save safetensors
    merged_model: PsiAlignForCodonDesign = copy.deepcopy(peft_model).merge_and_unload()
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    # 3. Generate HuggingFace Hub Model Card (YAML metadata + eval summary)
    card_lines = [
        "---",
        "license: mit",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "- biology",
        "- mrna",
        "- rna",
        "- grpo",
        "- dpo",
        "- rlvr",
        "- peft",
        "- lora",
        "- safetensors",
        "- triloom-bio",
        "---",
        "",
        "# Triloom PsiAlign — Physics-Verified m¹Ψ mRNA Codon Policy",
        "",
        "Post-trained RoPE + GQA + SwiGLU codon-conditioned RNA transformer aligned via",
        "**RLVR (GRPO)** and **DPO** with PEFT LoRA adapters against an exact",
        "$N^1$-methylpseudouridine ($\\text{m}^1\\Psi$) McCaskill partition-function and IVT manufacturing verifier.",
        "",
        "## Held-Out Test Evaluation",
        "",
        "| Policy | Verifier Reward | m¹Ψ Kozak P(unpaired) | m¹Ψ AUG P(unpaired) | m¹Ψ ΔG_ens (kcal/mol) | Human CAI | IVT Gate Pass |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, summary in eval_table.items():
        card_lines.append(
            f"| **{name}** | {summary.mean_reward:.3f} | "
            f"{summary.mean_kozak_unpaired:.1%} | {summary.mean_aug_unpaired:.1%} | "
            f"{summary.mean_m1psi_dg_kcal:.2f} | {summary.mean_cai:.3f} | "
            f"{summary.gate_pass_rate:.0%} |"
        )

    if inference_report:
        card_lines += [
            "",
            "## Production Inference Profiling (ONNX Runtime vs. PyTorch)",
            "",
            "| Backend | Mean Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Max |Δlogits| | Size (MB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for prof in inference_report.get("profiles", []):
            card_lines.append(
                f"| {prof['backend']} | {prof['mean_latency_ms']} | {prof['p95_latency_ms']} | "
                f"{prof['tokens_per_sec']} | {prof['max_abs_logit_diff']} | {prof['artifact_size_mb']} |"
            )

    card_lines += [
        "",
        "## Loading With `transformers` + `safetensors`",
        "",
        "```python",
        "from triloom_psialign import PsiAlignForCodonDesign, PsiAlignTokenizer, generate_synonymous_batch",
        "",
        'model = PsiAlignForCodonDesign.from_pretrained("path/to/merged_safetensors")',
        'tokenizer = PsiAlignTokenizer.from_pretrained("path/to/merged_safetensors")',
        'rollout = generate_synonymous_batch(model, tokenizer, "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSR", num_samples=4)',
        "print(rollout.cds_sequences[0])",
        "```",
        "",
    ]

    card_path = merged_dir / "README.md"
    card_path.write_text("\n".join(card_lines), encoding="utf-8")
    (root / "MODEL_CARD.md").write_text("\n".join(card_lines), encoding="utf-8")

    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "model_card": str(root / "MODEL_CARD.md"),
    }


def push_bundle_to_hf_hub(
    folder_path: str | Path,
    repo_id: str,
    repo_type: str = "model",
    private: bool = False,
) -> str:
    """Upload a saved model or Parquet dataset bundle to the HuggingFace Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder_path),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="Upload Triloom PsiAlign verified checkpoint / dataset",
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"
