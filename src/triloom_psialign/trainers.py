"""Supervised Baseline (SFT), Direct Preference Optimization (DPO), and
Group Relative Policy Optimization (GRPO / RLVR) Trainers with PEFT & Accelerate.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from datasets import Dataset, DatasetDict

from .dataset_builder import TranscriptPrompt
from .hf_adapters import PeftAdapterSpec, attach_peft_adapters, count_parameters
from .modeling_psialign import (
    PsiAlignForCodonDesign,
    generate_synonymous_batch,
    score_synonymous_logprobs,
)
from .tokenization_psialign import AA_TO_CODONS, HUMAN_CODON_FREQ, PsiAlignTokenizer
from .verifiers import BiophysicalReward, M1PsiBiophysicalVerifier


def _sample_human_mle_cds(
    protein: str,
    rng: np.random.Generator,
    temperature: float = 0.70,
) -> str:
    """Sample realistic host-frequency codon sequences mimicking natural human mRNA corpora."""
    codons: List[str] = []
    for aa in protein.strip().upper():
        choices = AA_TO_CODONS[aa]
        if len(choices) == 1:
            codons.append(choices[0])
            continue
        freqs = np.array([HUMAN_CODON_FREQ[c] for c in choices], dtype=np.float64)
        logits = np.log(np.maximum(freqs, 1e-6)) / max(temperature, 1e-3)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        codons.append(str(rng.choice(choices, p=probs)))
    return "".join(codons)


def compute_grpo_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute critic-free group-relative normalized advantages (DeepSeek-R1 GRPO)."""
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    if float(std.item()) < eps:
        return torch.zeros_like(rewards)
    return (rewards - mean) / (std + eps)


def compute_k3_kl_penalty(
    logprob_policy: torch.Tensor,
    logprob_ref: torch.Tensor,
) -> torch.Tensor:
    """Unbiased non-negative Schulman k3 KL estimator: ``expm1(r) - r`` where ``r = log(pi_ref / pi_theta)``."""
    log_ratio = (logprob_ref - logprob_policy).clamp(min=-20.0, max=20.0)
    return (torch.expm1(log_ratio) - log_ratio).clamp(min=0.0)


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form Direct Preference Optimization loss (Rafailov et al., 2023)."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    accuracy = (logits > 0).float().mean()
    return loss, chosen_rewards.detach().mean(), accuracy.detach()


@dataclass
class SFTConfig:
    steps: int = 36
    samples_per_prompt: int = 4
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    seed: int = 2026


@dataclass
class DPOConfig:
    epochs: int = 10
    candidates_per_prompt: int = 8
    min_reward_margin: float = 0.10
    beta: float = 0.15
    learning_rate: float = 2.5e-3
    grad_clip: float = 1.0
    peft_spec: PeftAdapterSpec = PeftAdapterSpec(r=8, lora_alpha=16, lora_dropout=0.0, use_dora=False)
    seed: int = 2026


@dataclass
class GRPOConfig:
    steps: int = 24
    group_size: int = 8
    ppo_epochs: int = 2
    clip_eps: float = 0.20
    kl_beta: float = 0.04
    entropy_coef: float = 0.005
    rollout_temperature: float = 1.05
    learning_rate: float = 3.0e-3
    grad_clip: float = 1.0
    peft_spec: PeftAdapterSpec = PeftAdapterSpec(r=8, lora_alpha=16, lora_dropout=0.0, use_dora=False)
    seed: int = 2026


@dataclass
class TrainingStepLog:
    step: int
    loss: float
    mean_reward: float
    max_reward: float
    mean_kozak_unpaired: float
    mean_cai: float
    gate_pass_rate: float
    kl_div: float
    entropy: float


@dataclass
class PolicyEvalSummary:
    policy_name: str
    split: str
    num_prompts: int
    mean_reward: float
    mean_m1psi_dg_kcal: float
    mean_u_dg_kcal: float
    mean_kozak_unpaired: float
    mean_aug_unpaired: float
    mean_cai: float
    gate_pass_rate: float
    trainable_params: int
    total_params: int
    per_prompt: List[Dict[str, object]]


def train_sft_baseline(
    model: PsiAlignForCodonDesign,
    tokenizer: PsiAlignTokenizer,
    prompts: Sequence[TranscriptPrompt],
    cfg: SFTConfig,
    device: Optional[torch.device] = None,
) -> Tuple[PsiAlignForCodonDesign, List[Dict[str, float]]]:
    """Pre-train an MLE human-CAI reference baseline policy using HuggingFace Accelerate."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    accelerator = Accelerator(cpu=(device is not None and device.type == "cpu"))
    target_device = device if device is not None else accelerator.device
    model = model.to(target_device)

    # Pre-generate realistic human-codon-usage training pairs
    train_pairs: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
    for prompt in prompts:
        syn_mask = tokenizer.build_synonymous_mask(prompt.protein, device=target_device)
        prompt_len = len(prompt.protein) + 2
        for _ in range(cfg.samples_per_prompt):
            cds = _sample_human_mle_cds(prompt.protein, rng=rng, temperature=0.55)
            ids = torch.tensor([tokenizer.encode_pair(prompt.protein, cds)], dtype=torch.long, device=target_device)
            train_pairs.append((ids, prompt_len, syn_mask))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.steps, 1))

    model.train()
    history: List[Dict[str, float]] = []
    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=target_device)
        batch_indices = rng.choice(len(train_pairs), size=min(8, len(train_pairs)), replace=False)
        for idx in batch_indices:
            ids, prompt_len, syn_mask = train_pairs[int(idx)]
            tok_lps, _ = score_synonymous_logprobs(model, ids, prompt_len, syn_mask)
            total_loss = total_loss + (-tok_lps.mean())
        loss = total_loss / len(batch_indices)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        history.append({"step": float(step), "sft_nll": float(loss.item())})

    model.eval()
    return model, history


def build_verifiable_preference_dataset(
    ref_model: PsiAlignForCodonDesign,
    tokenizer: PsiAlignTokenizer,
    verifier: M1PsiBiophysicalVerifier,
    prompts: Sequence[TranscriptPrompt],
    candidates_per_prompt: int = 8,
    min_margin: float = 0.08,
    seed: int = 2026,
) -> Dataset:
    """Roll out synonymous candidates from ``ref_model`` and build verified DPO preference pairs."""
    torch.manual_seed(seed)
    device = next(ref_model.parameters()).device
    rows: List[Dict[str, object]] = []

    for prompt in prompts:
        rollout = generate_synonymous_batch(
            ref_model,
            tokenizer,
            prompt.protein,
            num_samples=candidates_per_prompt,
            temperature=1.15,
            greedy=False,
            device=device,
        )
        scored: List[Tuple[float, str, BiophysicalReward]] = []
        for cds in rollout.cds_sequences:
            rep = verifier.verify(prompt.protein, cds, prompt.utr5, prompt.utr3)
            scored.append((rep.r_total, cds, rep))
        scored.sort(key=lambda item: item[0], reverse=True)

        # Pair top half against bottom half whenever verifier margin exceeds min_margin
        half = max(1, len(scored) // 2)
        for i in range(half):
            r_w, cds_w, rep_w = scored[i]
            for j in range(half, len(scored)):
                r_l, cds_l, rep_l = scored[j]
                margin = r_w - r_l
                if margin >= min_margin and cds_w != cds_l:
                    rows.append(
                        {
                            "prompt_id": prompt.prompt_id,
                            "protein": prompt.protein,
                            "utr5": prompt.utr5,
                            "utr3": prompt.utr3,
                            "chosen_cds": cds_w,
                            "rejected_cds": cds_l,
                            "chosen_reward": float(r_w),
                            "rejected_reward": float(r_l),
                            "reward_margin": float(margin),
                            "chosen_kozak_unpaired": float(rep_w.m1psi_kozak_unpaired),
                            "rejected_kozak_unpaired": float(rep_l.m1psi_kozak_unpaired),
                        }
                    )

    return Dataset.from_list(rows)


def train_dpo_peft(
    ref_model: PsiAlignForCodonDesign,
    tokenizer: PsiAlignTokenizer,
    verifier: M1PsiBiophysicalVerifier,
    prompts: Sequence[TranscriptPrompt],
    cfg: DPOConfig,
) -> Tuple[nn.Module, Dataset, List[TrainingStepLog]]:
    """Train a PEFT LoRA/DoRA policy via Direct Preference Optimization on verified pairs."""
    torch.manual_seed(cfg.seed)
    device = next(ref_model.parameters()).device

    pref_ds = build_verifiable_preference_dataset(
        ref_model=ref_model,
        tokenizer=tokenizer,
        verifier=verifier,
        prompts=prompts,
        candidates_per_prompt=cfg.candidates_per_prompt,
        min_margin=cfg.min_reward_margin,
        seed=cfg.seed,
    )
    if len(pref_ds) == 0:
        raise RuntimeError("No separable preference pairs met min_reward_margin")

    ref_frozen = copy.deepcopy(ref_model).to(device).eval()
    for p in ref_frozen.parameters():
        p.requires_grad_(False)

    policy_base = copy.deepcopy(ref_model).to(device)
    policy = attach_peft_adapters(policy_base, spec=cfg.peft_spec)
    policy.train()

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=1e-2,
    )

    # Pre-encode preference pairs & precompute frozen reference log-probs
    encoded_pairs: List[Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for row in pref_ds:
            prot = str(row["protein"])
            syn_mask = tokenizer.build_synonymous_mask(prot, device=device)
            prompt_len = len(prot) + 2
            w_ids = torch.tensor([tokenizer.encode_pair(prot, str(row["chosen_cds"]))], dtype=torch.long, device=device)
            l_ids = torch.tensor([tokenizer.encode_pair(prot, str(row["rejected_cds"]))], dtype=torch.long, device=device)
            ref_w_lp, _ = score_synonymous_logprobs(ref_frozen, w_ids, prompt_len, syn_mask)
            ref_l_lp, _ = score_synonymous_logprobs(ref_frozen, l_ids, prompt_len, syn_mask)
            encoded_pairs.append((w_ids, l_ids, prompt_len, syn_mask, ref_w_lp.sum(dim=-1), ref_l_lp.sum(dim=-1)))

    rng = np.random.default_rng(cfg.seed)
    logs: List[TrainingStepLog] = []

    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(encoded_pairs))
        epoch_losses: List[float] = []
        epoch_kls: List[float] = []
        epoch_ents: List[float] = []

        # Mini-batch DPO updates (batch size 8 pairs)
        for start in range(0, len(order), 8):
            batch_idxs = order[start : start + 8]
            optimizer.zero_grad(set_to_none=True)
            pol_w_list, pol_l_list, ref_w_list, ref_l_list = [], [], [], []
            kl_accum = []
            ent_accum = []

            for bi in batch_idxs:
                w_ids, l_ids, prompt_len, syn_mask, ref_w_sum, ref_l_sum = encoded_pairs[int(bi)]
                pw_tok, ent_w = score_synonymous_logprobs(policy, w_ids, prompt_len, syn_mask)
                pl_tok, _ = score_synonymous_logprobs(policy, l_ids, prompt_len, syn_mask)
                pol_w_list.append(pw_tok.sum(dim=-1))
                pol_l_list.append(pl_tok.sum(dim=-1))
                ref_w_list.append(ref_w_sum)
                ref_l_list.append(ref_l_sum)
                with torch.no_grad():
                    rw_tok, _ = score_synonymous_logprobs(ref_frozen, w_ids, prompt_len, syn_mask)
                    kl_accum.append(float(compute_k3_kl_penalty(pw_tok.detach(), rw_tok).mean().item()))
                    ent_accum.append(float(ent_w.detach().mean().item()))

            loss, _, _ = compute_dpo_loss(
                torch.cat(pol_w_list),
                torch.cat(pol_l_list),
                torch.cat(ref_w_list),
                torch.cat(ref_l_list),
                beta=cfg.beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
            epoch_kls.append(float(np.mean(kl_accum)))
            epoch_ents.append(float(np.mean(ent_accum)))

        # Quick greedy monitor across training prompts
        rewards, kozaks, cais, gates = [], [], [], []
        for p in prompts:
            rb = generate_synonymous_batch(policy, tokenizer, p.protein, num_samples=1, greedy=True, device=device)
            rep = verifier.verify(p.protein, rb.cds_sequences[0], p.utr5, p.utr3)
            rewards.append(rep.r_total)
            kozaks.append(rep.m1psi_kozak_unpaired)
            cais.append(rep.human_cai)
            gates.append(1.0 if rep.passed_hard_gates else 0.0)

        logs.append(
            TrainingStepLog(
                step=epoch,
                loss=float(np.mean(epoch_losses)),
                mean_reward=float(np.mean(rewards)),
                max_reward=float(np.max(rewards)),
                mean_kozak_unpaired=float(np.mean(kozaks)),
                mean_cai=float(np.mean(cais)),
                gate_pass_rate=float(np.mean(gates)),
                kl_div=float(np.mean(epoch_kls)),
                entropy=float(np.mean(epoch_ents)),
            )
        )

    policy.eval()
    return policy, pref_ds, logs


def train_grpo_peft(
    ref_model: PsiAlignForCodonDesign,
    tokenizer: PsiAlignTokenizer,
    verifier: M1PsiBiophysicalVerifier,
    prompts: Sequence[TranscriptPrompt],
    cfg: GRPOConfig,
) -> Tuple[nn.Module, List[TrainingStepLog]]:
    """Train a PEFT LoRA/DoRA policy via critic-free GRPO (RLVR) with verifiable m1Psi physics."""
    torch.manual_seed(cfg.seed)
    device = next(ref_model.parameters()).device

    ref_frozen = copy.deepcopy(ref_model).to(device).eval()
    for p in ref_frozen.parameters():
        p.requires_grad_(False)

    policy_base = copy.deepcopy(ref_model).to(device)
    policy = attach_peft_adapters(policy_base, spec=cfg.peft_spec)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.steps * cfg.ppo_epochs, 1), eta_min=cfg.learning_rate * 0.15
    )

    logs: List[TrainingStepLog] = []
    num_prompts = len(prompts)

    for step in range(1, cfg.steps + 1):
        # Cycle deterministically over 2 prompts per GRPO step for smooth low-variance updates
        step_prompts = [
            prompts[(2 * (step - 1) + offset) % num_prompts]
            for offset in range(min(2, num_prompts))
        ]

        rollout_records = []
        step_rewards: List[float] = []
        step_kozaks: List[float] = []
        step_cais: List[float] = []
        step_gates: List[float] = []

        for prompt in step_prompts:
            rollout = generate_synonymous_batch(
                policy,
                tokenizer,
                prompt.protein,
                num_samples=cfg.group_size,
                temperature=cfg.rollout_temperature,
                greedy=False,
                device=device,
            )
            syn_mask = tokenizer.build_synonymous_mask(prompt.protein, device=device)

            r_vals = []
            for cds in rollout.cds_sequences:
                rep = verifier.verify(prompt.protein, cds, prompt.utr5, prompt.utr3)
                r_vals.append(rep.r_total)
                step_rewards.append(rep.r_total)
                step_kozaks.append(rep.m1psi_kozak_unpaired)
                step_cais.append(rep.human_cai)
                step_gates.append(1.0 if rep.passed_hard_gates else 0.0)

            reward_tensor = torch.tensor(r_vals, dtype=torch.float32, device=device)
            advantages = compute_grpo_advantages(reward_tensor)

            with torch.no_grad():
                ref_lps, _ = score_synonymous_logprobs(
                    ref_frozen, rollout.full_input_ids, rollout.prompt_len, syn_mask
                )
            rollout_records.append((rollout, syn_mask, advantages, ref_lps))

        policy.train()
        last_loss = 0.0
        last_kl = 0.0
        last_ent = 0.0

        for _ in range(cfg.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            total_obj = torch.tensor(0.0, device=device)
            kl_list = []
            ent_list = []

            for rollout, syn_mask, advantages, ref_lps in rollout_records:
                new_lps, entropy = score_synonymous_logprobs(
                    policy, rollout.full_input_ids, rollout.prompt_len, syn_mask
                )
                old_lps = rollout.old_token_logprobs.detach()
                ratio = torch.exp((new_lps - old_lps).clamp(min=-10.0, max=10.0))  # (G, L)
                adv = advantages.unsqueeze(-1)  # (G, 1)

                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -torch.minimum(surr1, surr2).mean()

                kl_tok = compute_k3_kl_penalty(new_lps, ref_lps)
                kl_mean = kl_tok.mean()
                ent_mean = entropy.mean()

                total_obj = total_obj + pg_loss + cfg.kl_beta * kl_mean - cfg.entropy_coef * ent_mean
                kl_list.append(float(kl_mean.detach().item()))
                ent_list.append(float(ent_mean.detach().item()))

            loss = total_obj / len(rollout_records)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            last_loss = float(loss.item())
            last_kl = float(np.mean(kl_list))
            last_ent = float(np.mean(ent_list))

        logs.append(
            TrainingStepLog(
                step=step,
                loss=last_loss,
                mean_reward=float(np.mean(step_rewards)),
                max_reward=float(np.max(step_rewards)),
                mean_kozak_unpaired=float(np.mean(step_kozaks)),
                mean_cai=float(np.mean(step_cais)),
                gate_pass_rate=float(np.mean(step_gates)),
                kl_div=last_kl,
                entropy=last_ent,
            )
        )

    policy.eval()
    return policy, logs


@torch.no_grad()
def evaluate_policy(
    model: nn.Module,
    tokenizer: PsiAlignTokenizer,
    verifier: M1PsiBiophysicalVerifier,
    prompts: Sequence[TranscriptPrompt],
    policy_name: str,
    split_name: str = "test",
    best_of_n: int = 1,
    temperature: float = 0.7,
    seed: int = 2026,
) -> PolicyEvalSummary:
    """Evaluate a policy across prompts with exact canonical-U and m1Psi thermodynamics."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    trainable, total, _ = count_parameters(model)

    per_prompt: List[Dict[str, object]] = []
    for prompt in prompts:
        if best_of_n <= 1:
            rb = generate_synonymous_batch(
                model, tokenizer, prompt.protein, num_samples=1, greedy=True, device=device
            )
            chosen_cds = rb.cds_sequences[0]
            best_rep = verifier.verify(
                prompt.protein, chosen_cds, prompt.utr5, prompt.utr3, compute_canonical_u=True
            )
        else:
            rb = generate_synonymous_batch(
                model,
                tokenizer,
                prompt.protein,
                num_samples=best_of_n,
                temperature=temperature,
                greedy=False,
                device=device,
            )
            scored = [
                (
                    verifier.verify(prompt.protein, cds, prompt.utr5, prompt.utr3, compute_canonical_u=True),
                    cds,
                )
                for cds in rb.cds_sequences
            ]
            best_rep, chosen_cds = max(scored, key=lambda x: x[0].r_total)

        per_prompt.append(
            {
                "prompt_id": prompt.prompt_id,
                "target_name": prompt.target_name,
                "uniprot_ref": prompt.uniprot_ref,
                "cds_rna": chosen_cds,
                **asdict(best_rep),
            }
        )

    return PolicyEvalSummary(
        policy_name=policy_name,
        split=split_name,
        num_prompts=len(prompts),
        mean_reward=float(np.mean([r["r_total"] for r in per_prompt])),
        mean_m1psi_dg_kcal=float(np.mean([r["m1psi_dg_kcal"] for r in per_prompt])),
        mean_u_dg_kcal=float(np.mean([r["u_dg_kcal"] for r in per_prompt])),
        mean_kozak_unpaired=float(np.mean([r["m1psi_kozak_unpaired"] for r in per_prompt])),
        mean_aug_unpaired=float(np.mean([r["m1psi_aug_unpaired"] for r in per_prompt])),
        mean_cai=float(np.mean([r["human_cai"] for r in per_prompt])),
        gate_pass_rate=float(np.mean([1.0 if r["passed_hard_gates"] else 0.0 for r in per_prompt])),
        trainable_params=trainable,
        total_params=total,
        per_prompt=per_prompt,
    )
