"""Command-line interface (`psialign`) for RLVR post-training, ONNX profiling, and Hub export."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch
from datasets import DatasetDict

from .configuration_psialign import PsiAlignConfig
from .dataset_builder import build_prompt_dataset_dict, get_prompts, save_parquet_dataset
from .hf_adapters import PeftAdapterSpec, count_parameters
from .hub_export import push_bundle_to_hf_hub, save_hf_checkpoint_bundle
from .inference_bench import benchmark_inference_backends
from .modeling_psialign import PsiAlignForCodonDesign
from .plotting import render_rlvr_diagnostics_svg
from .tokenization_psialign import PsiAlignTokenizer
from .trainers import (
    DPOConfig,
    GRPOConfig,
    SFTConfig,
    evaluate_policy,
    train_dpo_peft,
    train_grpo_peft,
    train_sft_baseline,
)
from .verifiers import M1PsiBiophysicalVerifier


def run_full_benchmark(
    out_dir: str | Path = "benchmarks",
    checkpoint_dir: str | Path = "checkpoints",
    sft_steps: int = 36,
    dpo_epochs: int = 10,
    grpo_steps: int = 24,
    group_size: int = 8,
    use_dora: bool = False,
    seed: int = 2026,
    device_str: str = "cpu",
) -> Dict[str, object]:
    """Execute full end-to-end SFT -> DPO-LoRA -> GRPO-LoRA benchmark, Parquet & ONNX export."""
    out = Path(out_dir)
    ckpt = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str)
    torch.manual_seed(seed)

    tokenizer = PsiAlignTokenizer()
    verifier = M1PsiBiophysicalVerifier(max_span=42)
    train_prompts = get_prompts("train")
    test_prompts = get_prompts("test")

    # 1. Initialize custom HuggingFace RoPE + GQA + SwiGLU PreTrainedModel
    cfg = PsiAlignConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    base_model = PsiAlignForCodonDesign(cfg)

    # 2. Train MLE Human-CAI SFT reference baseline
    sft_model, sft_hist = train_sft_baseline(
        base_model,
        tokenizer,
        train_prompts,
        SFTConfig(steps=sft_steps, seed=seed),
        device=device,
    )

    # 3. Post-train with DPO + PEFT LoRA on verifier-ranked preference pairs
    peft_spec = PeftAdapterSpec(r=8, lora_alpha=16, lora_dropout=0.0, use_dora=use_dora)
    dpo_model, pref_ds, dpo_logs = train_dpo_peft(
        ref_model=sft_model,
        tokenizer=tokenizer,
        verifier=verifier,
        prompts=train_prompts,
        cfg=DPOConfig(epochs=dpo_epochs, peft_spec=peft_spec, seed=seed),
    )

    # 4. Post-train with GRPO (RLVR) + PEFT LoRA using exact m1Psi McCaskill verifier
    grpo_model, grpo_logs = train_grpo_peft(
        ref_model=sft_model,
        tokenizer=tokenizer,
        verifier=verifier,
        prompts=train_prompts,
        cfg=GRPOConfig(steps=grpo_steps, group_size=group_size, peft_spec=peft_spec, seed=seed),
    )

    # 5. Held-out test evaluation (exact canonical-U + m1Psi thermodynamics)
    eval_sft = evaluate_policy(
        sft_model, tokenizer, verifier, test_prompts, policy_name="SFT Base (MLE)", split_name="test", seed=seed
    )
    eval_dpo = evaluate_policy(
        dpo_model,
        tokenizer,
        verifier,
        test_prompts,
        policy_name="DPO + LoRA" if not use_dora else "DPO + DoRA",
        split_name="test",
        seed=seed,
    )
    eval_grpo = evaluate_policy(
        grpo_model,
        tokenizer,
        verifier,
        test_prompts,
        policy_name="GRPO + LoRA (RLVR)" if not use_dora else "GRPO + DoRA (RLVR)",
        split_name="test",
        seed=seed,
    )

    eval_table = {
        eval_sft.policy_name: eval_sft,
        eval_dpo.policy_name: eval_dpo,
        eval_grpo.policy_name: eval_grpo,
    }

    # 6. Export HuggingFace Parquet Dataset (prompts + verified DPO preference pairs)
    prompt_dd = build_prompt_dataset_dict()
    full_dd = DatasetDict({**prompt_dd, "dpo_preferences": pref_ds})
    dataset_checksums = save_parquet_dataset(full_dd, out / "hf_dataset")

    # 7. Merge GRPO PEFT adapters -> ONNX FP32/INT8 latency & numerical parity benchmark
    merged_grpo = copy.deepcopy(grpo_model).merge_and_unload()
    inference_report = benchmark_inference_backends(
        merged_grpo,
        work_dir=ckpt / "onnx_bench",
        batch_size=4,
        seq_len=80,
    )

    # 8. Save HuggingFace safetensors checkpoint bundle & Model Card
    bundle_paths = save_hf_checkpoint_bundle(
        peft_model=grpo_model,
        tokenizer=tokenizer,
        out_dir=ckpt / "hf_bundle",
        eval_table=eval_table,
        inference_report=inference_report,
    )
    # Copy Model Card into benchmarks/ so it is tracked cleanly in Git
    (out / "MODEL_CARD.md").write_text(
        Path(bundle_paths["model_card"]).read_text(encoding="utf-8"), encoding="utf-8"
    )

    # 9. Render two-panel diagnostic SVG
    svg_path = render_rlvr_diagnostics_svg(
        grpo_logs=grpo_logs,
        dpo_logs=dpo_logs,
        eval_summaries=[eval_sft, eval_dpo, eval_grpo],
        inference_report=inference_report,
        out_path=out / "psialign_rlvr_diagnostics.svg",
    )

    trainable_p, total_p, trainable_pct = count_parameters(grpo_model)
    report: Dict[str, object] = {
        "model_architecture": {
            "model_type": cfg.model_type,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "total_params": total_p,
            "peft_trainable_params": trainable_p,
            "peft_trainable_percent": round(trainable_pct, 2),
            "peft_method": "DoRA" if use_dora else "LoRA",
            "lora_r": peft_spec.r,
        },
        "sft_final_nll": round(sft_hist[-1]["sft_nll"], 4),
        "dpo_preference_pairs": len(pref_ds),
        "dataset_parquet_sha256": dataset_checksums,
        "heldout_evaluation": {k: asdict(v) for k, v in eval_table.items()},
        "grpo_trajectory": [asdict(x) for x in grpo_logs],
        "dpo_trajectory": [asdict(x) for x in dpo_logs],
        "inference_benchmark": inference_report,
        "svg_figure": str(svg_path),
    }

    (out / "psialign_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Emit crisp Markdown leaderboard
    lb = [
        "# Triloom PsiAlign — Held-Out Test Leaderboard",
        "",
        "| Policy | Verifier Reward | m¹Ψ Kozak P(unpaired) | m¹Ψ AUG P(unpaired) | m¹Ψ ΔG_ens (kcal/mol) | Human CAI | IVT Gate Pass |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, summ in eval_table.items():
        lb.append(
            f"| **{name}** | {summ.mean_reward:.3f} | {summ.mean_kozak_unpaired:.1%} | "
            f"{summ.mean_aug_unpaired:.1%} | {summ.mean_m1psi_dg_kcal:.2f} | "
            f"{summ.mean_cai:.3f} | {summ.gate_pass_rate:.0%} |"
        )
    (out / "latest_leaderboard.md").write_text("\n".join(lb) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="psialign",
        description="Triloom PsiAlign: Physics-Verified RLVR (GRPO & DPO) for HuggingFace RNA Codon LMs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", help="Run SFT -> DPO-LoRA -> GRPO-LoRA benchmark + ONNX & Parquet export")
    b.add_argument("--out-dir", default="benchmarks")
    b.add_argument("--checkpoint-dir", default="checkpoints")
    b.add_argument("--sft-steps", type=int, default=36)
    b.add_argument("--dpo-epochs", type=int, default=10)
    b.add_argument("--grpo-steps", type=int, default=24)
    b.add_argument("--group-size", type=int, default=8)
    b.add_argument("--use-dora", action="store_true")
    b.add_argument("--seed", type=int, default=2026)
    b.add_argument("--device", default="cpu")

    ds = sub.add_parser("build-dataset", help="Export curated mRNA prompts as HuggingFace Parquet dataset")
    ds.add_argument("--out-dir", default="benchmarks/hf_dataset")

    push = sub.add_parser("push-hub", help="Push a saved safetensors model or Parquet dataset to HuggingFace Hub")
    push.add_argument("folder", help="Path to merged_safetensors, peft_adapter, or hf_dataset directory")
    push.add_argument("repo_id", help="HuggingFace repo id, e.g. TriloomBio/triloom-psialign-grpo")
    push.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    push.add_argument("--private", action="store_true")

    args = parser.parse_args()
    if args.cmd == "benchmark":
        rep = run_full_benchmark(
            out_dir=args.out_dir,
            checkpoint_dir=args.checkpoint_dir,
            sft_steps=args.sft_steps,
            dpo_epochs=args.dpo_epochs,
            grpo_steps=args.grpo_steps,
            group_size=args.group_size,
            use_dora=args.use_dora,
            seed=args.seed,
            device_str=args.device,
        )
        print(json.dumps(rep["inference_benchmark"], indent=2))
        print(f"Benchmark complete -> {Path(args.out_dir) / 'psialign_report.json'}")
    elif args.cmd == "build-dataset":
        checksums = save_parquet_dataset(build_prompt_dataset_dict(), args.out_dir)
        print(json.dumps(checksums, indent=2))
    elif args.cmd == "push-hub":
        url = push_bundle_to_hf_hub(args.folder, args.repo_id, repo_type=args.repo_type, private=args.private)
        print(f"Published to HuggingFace Hub: {url}")


if __name__ == "__main__":
    main()
