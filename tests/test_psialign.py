"""Comprehensive ML engineering & mathematical verification test suite for Triloom PsiAlign."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM

import triloom_psialign

from triloom_psialign import (
    DPOConfig,
    GRPOConfig,
    HBA1_UTR5,
    HBB_UTR3,
    M1PsiBiophysicalVerifier,
    PeftAdapterSpec,
    PsiAlignConfig,
    PsiAlignForCodonDesign,
    PsiAlignTokenizer,
    SFTConfig,
    attach_peft_adapters,
    benchmark_inference_backends,
    build_prompt_dataset_dict,
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_k3_kl_penalty,
    compute_local_mccaskill,
    count_parameters,
    generate_synonymous_batch,
    get_prompts,
    save_hf_checkpoint_bundle,
    save_parquet_dataset,
    score_synonymous_logprobs,
    train_dpo_peft,
    train_grpo_peft,
    train_sft_baseline,
    translate_rna,
)


def _tiny_model(seed: int = 7) -> tuple[PsiAlignForCodonDesign, PsiAlignTokenizer]:
    torch.manual_seed(seed)
    tok = PsiAlignTokenizer()
    cfg = PsiAlignConfig(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return PsiAlignForCodonDesign(cfg), tok


def test_hf_automodel_and_safetensors_roundtrip(tmp_path: Path) -> None:
    model, tok = _tiny_model()
    model.eval()
    save_dir = tmp_path / "hf_ckpt"
    model.save_pretrained(str(save_dir), safe_serialization=True)
    tok.save_pretrained(save_dir)

    assert (save_dir / "model.safetensors").exists()
    assert (save_dir / "config.json").exists()

    loaded_cfg = AutoConfig.from_pretrained(str(save_dir))
    assert loaded_cfg.model_type == "triloom_psialign"
    loaded_model = AutoModelForCausalLM.from_pretrained(str(save_dir)).eval()

    sample = torch.tensor([tok.encode_prompt("MGVHECPAWL")], dtype=torch.long)
    with torch.no_grad():
        logits_orig = model(input_ids=sample).logits
        logits_reloaded = loaded_model(input_ids=sample).logits
    assert torch.max(torch.abs(logits_orig - logits_reloaded)).item() < 1e-6


def test_synonymous_decoding_invariant_and_logprob_consistency() -> None:
    model, tok = _tiny_model()
    protein = "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSR"
    rollout = generate_synonymous_batch(model, tok, protein, num_samples=6, temperature=1.1)

    assert len(rollout.cds_sequences) == 6
    for cds in rollout.cds_sequences:
        assert len(cds) == 3 * len(protein)
        assert translate_rna(cds) == protein

    # Verify scored log-probs match generation-time log-probs exactly
    syn_mask = tok.build_synonymous_mask(protein)
    with torch.no_grad():
        re_lps, ent = score_synonymous_logprobs(model, rollout.full_input_ids, rollout.prompt_len, syn_mask)
    assert torch.max(torch.abs(re_lps - rollout.old_token_logprobs)).item() < 1e-5
    assert torch.all(ent >= 0.0)


@pytest.mark.parametrize("use_dora", [False, True])
def test_peft_lora_and_dora_isolation_and_merge_parity(use_dora: bool) -> None:
    base, tok = _tiny_model()
    base.eval()
    peft_model = attach_peft_adapters(
        copy.deepcopy(base),
        spec=PeftAdapterSpec(r=4, lora_alpha=8, lora_dropout=0.0, use_dora=use_dora),
    )
    trainable, total, pct = count_parameters(peft_model)
    assert 0 < trainable < total
    assert pct < 40.0

    # Perturb LoRA B weights so adapter effect is non-zero before testing merge parity
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    peft_model.eval()
    sample = torch.tensor([tok.encode_prompt("MGVHECPAWL")], dtype=torch.long)
    with torch.no_grad():
        peft_logits = peft_model(input_ids=sample).logits
        merged = copy.deepcopy(peft_model).merge_and_unload().eval()
        merged_logits = merged(input_ids=sample).logits

    assert torch.max(torch.abs(peft_logits - merged_logits)).item() < 1e-5


def test_grpo_math_and_m1psi_stabilization() -> None:
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    adv = compute_grpo_advantages(rewards)
    assert abs(float(adv.mean().item())) < 1e-6
    assert abs(float(adv.std(unbiased=False).item()) - 1.0) < 1e-5

    # Unbiased Schulman k3 KL is strictly >= 0 everywhere and 0 iff logp_pol == logp_ref
    lp_pol = torch.tensor([-0.5, -1.2, -2.5, -0.1])
    lp_ref = torch.tensor([-0.8, -1.2, -1.9, -0.4])
    k3 = compute_k3_kl_penalty(lp_pol, lp_ref)
    assert torch.all(k3 >= -1e-7)
    assert abs(float(k3[1].item())) < 1e-7

    # m1Psi stacking stabilizes AU/GU-containing RNA helices relative to canonical U
    stem_rna = "GGGAUAUAAUCCCGGGAAAUUUCCCGGG"
    dg_m1psi, u_m1psi = compute_local_mccaskill(stem_rna, chemistry="m1psi", max_span=28)
    dg_u, _ = compute_local_mccaskill(stem_rna, chemistry="u", max_span=28)
    assert dg_m1psi < dg_u
    assert np.all((u_m1psi >= 0.0) & (u_m1psi <= 1.0))

    # DPO loss sanity check
    loss_good, _, acc_good = compute_dpo_loss(
        torch.tensor([-2.0]), torch.tensor([-5.0]), torch.tensor([-3.0]), torch.tensor([-3.0]), beta=0.2
    )
    loss_bad, _, acc_bad = compute_dpo_loss(
        torch.tensor([-5.0]), torch.tensor([-2.0]), torch.tensor([-3.0]), torch.tensor([-3.0]), beta=0.2
    )
    assert float(loss_good.item()) < float(loss_bad.item())
    assert float(acc_good.item()) == 1.0 and float(acc_bad.item()) == 0.0


def test_end_to_end_sft_dpo_grpo_parquet_and_onnx(tmp_path: Path) -> None:
    model, tok = _tiny_model(seed=42)
    verifier = M1PsiBiophysicalVerifier(max_span=32)
    prompts = get_prompts("train")[:2]

    # 1. SFT baseline
    sft_model, sft_hist = train_sft_baseline(model, tok, prompts, SFTConfig(steps=6, samples_per_prompt=2, seed=42))
    assert sft_hist[-1]["sft_nll"] < sft_hist[0]["sft_nll"]

    # 2. DPO + PEFT LoRA
    dpo_model, pref_ds, dpo_logs = train_dpo_peft(
        sft_model, tok, verifier, prompts, DPOConfig(epochs=2, candidates_per_prompt=4, min_reward_margin=0.01, seed=42)
    )
    assert len(pref_ds) > 0
    assert len(dpo_logs) == 2

    # 3. GRPO + PEFT LoRA
    grpo_model, grpo_logs = train_grpo_peft(
        sft_model, tok, verifier, prompts, GRPOConfig(steps=3, group_size=4, ppo_epochs=1, seed=42)
    )
    assert len(grpo_logs) == 3
    assert all(log.kl_div >= 0.0 for log in grpo_logs)

    # 4. HF Datasets Parquet round-trip
    dd = build_prompt_dataset_dict()
    checksums = save_parquet_dataset(dd, tmp_path / "ds")
    assert "train-00000-of-00001.parquet" in checksums
    reloaded = load_dataset("parquet", data_files={"train": str(tmp_path / "ds/data/train-00000-of-00001.parquet")})
    assert len(reloaded["train"]) == len(dd["train"])

    # 5. Safetensors HF bundle + ONNX Runtime numerical parity
    merged = copy.deepcopy(grpo_model).merge_and_unload()
    bundle = save_hf_checkpoint_bundle(grpo_model, tok, tmp_path / "bundle", eval_table={})
    assert (Path(bundle["merged_dir"]) / "model.safetensors").exists()
    assert (Path(bundle["adapter_dir"]) / "adapter_model.safetensors").exists()

    inf_rep = benchmark_inference_backends(merged, work_dir=tmp_path / "onnx", batch_size=2, seq_len=32, warmup_iters=1, bench_iters=3)
    ort_prof = inf_rep["profiles"][1]
    assert ort_prof["max_abs_logit_diff"] < 1e-4


def test_quickstart_colab_notebook_schema_and_syntax() -> None:
    assert triloom_psialign.__version__ == "0.2.2"
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "psialign_quickstart.ipynb"
    assert nb_path.exists(), f"Missing quickstart notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    executed_cells = [c for c in code_cells if c.get("outputs")]
    assert len(executed_cells) >= 3
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        compile(src, f"psialign_quickstart.ipynb#cell-{idx}", "exec")
