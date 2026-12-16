"""HuggingFace PretrainedConfig for Triloom PsiAlign codon-conditioned RNA transformers."""

from __future__ import annotations

from transformers import AutoConfig, PretrainedConfig


class PsiAlignConfig(PretrainedConfig):
    """Configuration for the RoPE + GQA + SwiGLU codon-conditioned RNA transformer.

    Compatible with HuggingFace ``AutoConfig``, ``AutoModelForCausalLM``,
    ``peft.LoraConfig`` (including DoRA), and ``safetensors`` serialization.
    """

    model_type = "triloom_psialign"

    def __init__(
        self,
        vocab_size: int = 96,
        hidden_size: int = 128,
        intermediate_size: int = 384,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        max_position_embeddings: int = 512,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        **kwargs,
    ) -> None:
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.attention_dropout = float(attention_dropout)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


AutoConfig.register("triloom_psialign", PsiAlignConfig)
PsiAlignConfig.register_for_auto_class("AutoConfig")
