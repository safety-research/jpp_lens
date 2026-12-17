"""Tiny CPU-only Gemma 2, Gemma 3 and Llama text models for the LRP-surgery tests.

Like :mod:`workspace_lens.tests.tiny_gemma_olmo`, these build the real
transformers classes from shrunk configs, so the classes the surgery patches on
the full models — ``Gemma2RMSNorm`` / ``Gemma3RMSNorm`` ((1 + w) in fp32, four
per block), ``Gemma2MLP`` / ``Gemma3MLP`` (GELU-tanh), ``LlamaRMSNorm`` (weight
after the downcast) and ``LlamaMLP`` (SiLU) — exercise the patchers for real.
Gemma 3's attention keeps its ``q_norm`` and ``k_norm``, which the LN-rule must
leave alone.

The Gemma 3 multimodal fixture is the ``Gemma3ForConditionalGeneration`` that
``google/gemma-3-4b-pt`` and larger load as: the text decoder at
``model.language_model`` beside a SigLIP vision tower and the
``multi_modal_projector``, whose ``mm_soft_emb_norm`` is a ``Gemma3RMSNorm``
that the surgery must skip.
"""

from __future__ import annotations

from transformers import AutoConfig
from transformers.models.gemma2 import Gemma2ForCausalLM
from transformers.models.gemma3 import Gemma3ForCausalLM, Gemma3ForConditionalGeneration
from transformers.models.gemma3.configuration_gemma3 import Gemma3Config
from transformers.models.llama import LlamaForCausalLM

from workspace_lens.tests.tiny_gemma_olmo import (
    _TINY_ATTENTION_CONFIG_KWARGS,
    _randomly_initialised,
)

_TINY_GEMMA_TEXT_CONFIG_KWARGS = dict(
    **_TINY_ATTENTION_CONFIG_KWARGS,
    hidden_activation="gelu_pytorch_tanh",
    query_pre_attn_scalar=8,
)


def build_tiny_gemma2() -> Gemma2ForCausalLM:
    """A tiny Gemma 2 model on CPU: GELU-tanh gated MLP, four ``Gemma2RMSNorm``
    per block plus the final norm, attention and final-logit soft-capping."""
    config = AutoConfig.for_model(
        "gemma2",
        **_TINY_GEMMA_TEXT_CONFIG_KWARGS,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
    )
    return _randomly_initialised(Gemma2ForCausalLM, config)  # type: ignore[return-value]


def build_tiny_gemma3() -> Gemma3ForCausalLM:
    """A tiny Gemma 3 text model on CPU (``google/gemma-3-1b-pt``'s classes):
    GELU-tanh gated MLP, four ``Gemma3RMSNorm`` per block plus the final norm,
    q/k norms in attention."""
    config = AutoConfig.for_model("gemma3_text", **_TINY_GEMMA_TEXT_CONFIG_KWARGS)
    return _randomly_initialised(Gemma3ForCausalLM, config)  # type: ignore[return-value]


def build_tiny_gemma3_multimodal() -> Gemma3ForConditionalGeneration:
    """The same tiny Gemma 3 decoder inside the multimodal wrapper, with a
    one-layer SigLIP vision tower and the ``multi_modal_projector``."""
    config = Gemma3Config(
        text_config=_TINY_GEMMA_TEXT_CONFIG_KWARGS,
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
        ),
        mm_tokens_per_image=4,
    )
    return _randomly_initialised(Gemma3ForConditionalGeneration, config)  # type: ignore[return-value]


def build_tiny_llama() -> LlamaForCausalLM:
    """A tiny Llama model on CPU: SiLU gated MLP, input and post-attention
    ``LlamaRMSNorm`` per block plus the final norm."""
    config = AutoConfig.for_model("llama", **_TINY_ATTENTION_CONFIG_KWARGS, hidden_act="silu")
    return _randomly_initialised(LlamaForCausalLM, config)  # type: ignore[return-value]
