"""Triloom PsiAlign: Physics-Verified RLVR (GRPO & DPO) Post-Training of RNA Codon LMs."""

from .configuration_psialign import PsiAlignConfig
from .dataset_builder import (
    CURATED_PROMPTS,
    HBA1_UTR5,
    HBB_UTR3,
    TranscriptPrompt,
    build_prompt_dataset_dict,
    get_prompts,
    save_parquet_dataset,
)
from .hf_adapters import (
    DEFAULT_PSIALIGN_LORA_TARGETS,
    PeftAdapterSpec,
    attach_peft_adapters,
    count_parameters,
    load_external_hf_backbone_with_peft,
)
from .hub_export import push_bundle_to_hf_hub, save_hf_checkpoint_bundle
from .inference_bench import benchmark_inference_backends, export_to_onnx
from .modeling_psialign import (
    PsiAlignForCodonDesign,
    RolloutBatch,
    generate_synonymous_batch,
    score_synonymous_logprobs,
)
from .tokenization_psialign import PsiAlignTokenizer, translate_rna
from .trainers import (
    DPOConfig,
    GRPOConfig,
    PolicyEvalSummary,
    SFTConfig,
    TrainingStepLog,
    build_verifiable_preference_dataset,
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_k3_kl_penalty,
    evaluate_policy,
    train_dpo_peft,
    train_grpo_peft,
    train_sft_baseline,
)
from .verifiers import (
    BiophysicalReward,
    M1PsiBiophysicalVerifier,
    compute_human_cai,
    compute_local_mccaskill,
)

__version__ = "0.2.1"

__all__ = [
    "BiophysicalReward",
    "CURATED_PROMPTS",
    "DEFAULT_PSIALIGN_LORA_TARGETS",
    "DPOConfig",
    "GRPOConfig",
    "HBA1_UTR5",
    "HBB_UTR3",
    "M1PsiBiophysicalVerifier",
    "PeftAdapterSpec",
    "PolicyEvalSummary",
    "PsiAlignConfig",
    "PsiAlignForCodonDesign",
    "PsiAlignTokenizer",
    "RolloutBatch",
    "SFTConfig",
    "TrainingStepLog",
    "TranscriptPrompt",
    "attach_peft_adapters",
    "benchmark_inference_backends",
    "build_prompt_dataset_dict",
    "build_verifiable_preference_dataset",
    "compute_dpo_loss",
    "compute_grpo_advantages",
    "compute_human_cai",
    "compute_k3_kl_penalty",
    "compute_local_mccaskill",
    "count_parameters",
    "evaluate_policy",
    "export_to_onnx",
    "generate_synonymous_batch",
    "get_prompts",
    "load_external_hf_backbone_with_peft",
    "push_bundle_to_hf_hub",
    "save_hf_checkpoint_bundle",
    "save_parquet_dataset",
    "score_synonymous_logprobs",
    "train_dpo_peft",
    "train_grpo_peft",
    "train_sft_baseline",
    "translate_rna",
]
