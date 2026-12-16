"""Custom HuggingFace PreTrainedModel: RoPE + GQA + SwiGLU Codon-Conditioned Transformer.

Supports:
- ``AutoModelForCausalLM`` registration & ``safetensors`` serialization
- ``peft`` LoRA and DoRA adapters on attention & SwiGLU projection matrices
- ``torch.nn.functional.scaled_dot_product_attention`` (SDPA / FlashAttention)
- Batched synonymous-constrained decoding guaranteeing 100% protein-identical CDS outputs
- Exact masked per-token log-probability scoring for GRPO / RLVR and DPO trainers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_psialign import PsiAlignConfig
from .tokenization_psialign import PsiAlignTokenizer


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.to(torch.float32)).to(input_dtype)


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Self-Attention with RoPE and PyTorch SDPA."""

    def __init__(self, config: PsiAlignConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Build combined causal + key-padding additive mask for ONNX & SDPA parity
            causal = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device),
                diagonal=1,
            )
            key_pad = attention_mask[:, None, None, :] == 0  # (B, 1, 1, T)
            combined = causal[None, None, :, :] | key_pad
            additive_mask = torch.zeros(
                (bsz, 1, seq_len, seq_len), dtype=q.dtype, device=hidden_states.device
            )
            additive_mask = additive_mask.masked_fill(combined, -1e4)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=additive_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer, 2020)."""

    def __init__(self, config: PsiAlignConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PsiAlignDecoderLayer(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE-GQA and SwiGLU."""

    def __init__(self, config: PsiAlignConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class PsiAlignBackbone(nn.Module):
    """Core stacked decoder backbone."""

    def __init__(self, config: PsiAlignConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [PsiAlignDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head_dim = config.hidden_size // config.num_attention_heads

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        cos, sin = _build_rope_cache(
            seq_len=seq_len,
            head_dim=self.head_dim,
            theta=self.config.rope_theta,
            device=input_ids.device,
            dtype=hidden_states.dtype,
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos=cos, sin=sin, attention_mask=attention_mask)
        return self.norm(hidden_states)


@dataclass
class RolloutBatch:
    """Container for a group of synonymous-constrained rollouts for a single protein."""

    protein: str
    full_input_ids: torch.Tensor        # (G, prompt_len + L + 1)
    codon_token_ids: torch.Tensor       # (G, L)
    old_token_logprobs: torch.Tensor    # (G, L)
    cds_sequences: List[str]
    prompt_len: int


class PsiAlignForCodonDesign(PreTrainedModel, GenerationMixin):
    """HuggingFace PreTrainedModel for protein-conditioned mRNA codon design & RLVR."""

    config_class = PsiAlignConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def __init__(self, config: PsiAlignConfig) -> None:
        super().__init__(config)
        self.model = PsiAlignBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        hidden_states = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            out["attention_mask"] = attention_mask
        return out


def score_synonymous_logprobs(
    model: nn.Module,
    full_input_ids: torch.Tensor,
    prompt_len: int,
    syn_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked per-codon log-probabilities and Shannon entropies.

    Parameters
    ----------
    model:
        Base ``PsiAlignForCodonDesign`` or ``PeftModel`` wrapper.
    full_input_ids:
        Tensor of shape ``(B, prompt_len + L + 1)`` containing
        ``[<bos>, aa_0..aa_{L-1}, <sep>, c_0..c_{L-1}, <eos>]``.
    prompt_len:
        Index of the first codon token ``c_0`` (equals ``len(protein) + 2``).
    syn_mask:
        Boolean tensor of shape ``(L, vocab_size)`` where True marks valid synonymous codons.

    Returns
    -------
    token_logprobs : Tensor of shape ``(B, L)``
        ``log pi(c_t | prompt, c_{<t})`` normalized strictly over valid synonymous codons.
    token_entropy : Tensor of shape ``(B, L)``
        Shannon entropy (nats) over the synonymous codon simplex at each position.
    """
    seq_len = syn_mask.shape[0]
    outputs = model(input_ids=full_input_ids)
    logits = outputs.logits  # (B, T, V)

    # Prediction for c_t comes from logits at index (prompt_len - 1 + t)
    codon_logits = logits[:, prompt_len - 1 : prompt_len - 1 + seq_len, :]  # (B, L, V)
    masked_logits = codon_logits.masked_fill(~syn_mask.unsqueeze(0), -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs.exp()

    target_codons = full_input_ids[:, prompt_len : prompt_len + seq_len]  # (B, L)
    token_logprobs = log_probs.gather(dim=-1, index=target_codons.unsqueeze(-1)).squeeze(-1)
    token_entropy = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)
    return token_logprobs, token_entropy


@torch.no_grad()
def generate_synonymous_batch(
    model: nn.Module,
    tokenizer: PsiAlignTokenizer,
    protein: str,
    num_samples: int = 8,
    temperature: float = 1.0,
    greedy: bool = False,
    device: Optional[torch.device] = None,
) -> RolloutBatch:
    """Autoregressively decode a batch of 100% protein-identical synonymous CDSs."""
    was_training = model.training
    model.eval()

    if device is None:
        device = next(model.parameters()).device

    prompt_ids = tokenizer.encode_prompt(protein)
    prompt_len = len(prompt_ids)
    prot_len = len(protein.strip())
    syn_mask = tokenizer.build_synonymous_mask(protein, device=device)  # (L, V)

    seq = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(num_samples, 1)
    chosen_ids: List[torch.Tensor] = []
    chosen_logprobs: List[torch.Tensor] = []

    temp = max(float(temperature), 1e-4)
    for pos in range(prot_len):
        logits = model(input_ids=seq).logits[:, -1, :]  # (G, V)
        valid_mask = syn_mask[pos].unsqueeze(0)  # (1, V)
        masked_logits = logits.masked_fill(~valid_mask, -1e9)
        log_probs_unscaled = F.log_softmax(masked_logits, dim=-1)

        if greedy:
            next_tok = masked_logits.argmax(dim=-1)
        else:
            probs = F.softmax(masked_logits / temp, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

        tok_lp = log_probs_unscaled.gather(dim=-1, index=next_tok.unsqueeze(-1)).squeeze(-1)
        chosen_ids.append(next_tok)
        chosen_logprobs.append(tok_lp)
        seq = torch.cat([seq, next_tok.unsqueeze(-1)], dim=1)

    eos_col = torch.full((num_samples, 1), tokenizer.eos_token_id, dtype=torch.long, device=device)
    full_ids = torch.cat([seq, eos_col], dim=1)
    codon_tensor = torch.stack(chosen_ids, dim=1)
    logprob_tensor = torch.stack(chosen_logprobs, dim=1)

    cds_sequences = [tokenizer.decode_cds(row.tolist()) for row in codon_tensor]
    if was_training:
        model.train()

    return RolloutBatch(
        protein=protein.strip().upper(),
        full_input_ids=full_ids,
        codon_token_ids=codon_tensor,
        old_token_logprobs=logprob_tensor,
        cds_sequences=cds_sequences,
        prompt_len=prompt_len,
    )


AutoModelForCausalLM.register(PsiAlignConfig, PsiAlignForCodonDesign)
PsiAlignForCodonDesign.register_for_auto_class("AutoModelForCausalLM")
