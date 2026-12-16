"""PEFT (LoRA / DoRA) injection helpers and external HuggingFace Hub backbone adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

DEFAULT_PSIALIGN_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class PeftAdapterSpec:
    """Configuration for PEFT LoRA / DoRA post-training adapters."""

    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    use_dora: bool = False
    target_modules: Tuple[str, ...] = DEFAULT_PSIALIGN_LORA_TARGETS


def attach_peft_adapters(
    model: nn.Module,
    spec: PeftAdapterSpec | None = None,
    task_type: TaskType = TaskType.CAUSAL_LM,
) -> PeftModel:
    """Wrap a HuggingFace PreTrainedModel with LoRA or DoRA trainable adapters."""
    cfg = spec or PeftAdapterSpec()
    lora_cfg = LoraConfig(
        task_type=task_type,
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        use_dora=cfg.use_dora,
        bias="none",
        target_modules=list(cfg.target_modules),
    )
    return get_peft_model(model, lora_cfg)


def count_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """Return ``(trainable_params, total_params, trainable_percent)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(total, 1)
    return trainable, total, pct


def load_external_hf_backbone_with_peft(
    model_id: str,
    target_modules: Iterable[str] = ("query", "key", "value", "dense"),
    r: int = 8,
    lora_alpha: int = 16,
    use_dora: bool = False,
    trust_remote_code: bool = True,
):
    """Load an external HuggingFace Hub RNA/Codon LM (e.g. RNA-FM, RiNALMo, CodonTransformer)
    and attach PEFT LoRA/DoRA adapters for biophysical post-training.

    Requires network access (or local HF cache) for downloading ``model_id``.
    """
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    backbone = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        use_dora=use_dora,
        bias="none",
        target_modules=list(target_modules),
    )
    peft_model = get_peft_model(backbone, lora_cfg)
    return tokenizer, peft_model
