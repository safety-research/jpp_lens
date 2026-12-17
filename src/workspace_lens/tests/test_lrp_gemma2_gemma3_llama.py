"""Tests for the Gemma 2, Gemma 3 and Llama LRP registrations, mirroring
test_lrp_gemma_olmo.py's guarantees:

1. Forward values are unchanged: bit-exact under the detach-only rules
   (LN-rule, half-rule), in fp32 and in bf16 with non-unit weights; equal up
   to kernel dust under the identity rule (the GELU-tanh rewrite on Gemma, the
   SiLU rewrite on Llama).
2. The patch report covers exactly the residual-stream norms (Gemma's four per
   block, Llama's two, the final norm) and every block MLP, leaves Gemma 3's
   q/k norms alone, and skips Gemma 3's vision tower and multi_modal_projector.
3. The LN-rule gradient is the fixed diagonal scale with the (1 + w) weight on
   Gemma and the plain weight on Llama.
4. Exiting the context restores stock behaviour bit-exactly.
"""

from __future__ import annotations

import pytest
import torch as t

from workspace_lens.lrp.lrp import (
    LrpRuleConfig,
    apply_lrp_rules,
    is_attention_internal_norm,
    is_multimodal_tower_module,
    lrp_rule_config_for_mode,
)
from workspace_lens.tests.tiny_gemma_llama import (
    build_tiny_gemma2,
    build_tiny_gemma3,
    build_tiny_gemma3_multimodal,
    build_tiny_llama,
)
from workspace_lens.tests.tiny_gemma_olmo import TINY_D_MODEL
from workspace_lens.tests.tiny_qwen import last_hidden_state_BSN
from workspace_lens.tests.tiny_qwen import (
    random_tiny_qwen_input_ids as random_tiny_input_ids,
)

GEMMA_BLOCK_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)
LLAMA_BLOCK_NORMS = ("input_layernorm", "post_attention_layernorm")

DETACH_ONLY_RULES = LrpRuleConfig(ln_rule=True, identity_rule=False, half_rule=True)
FULL_RULES = lrp_rule_config_for_mode("rlens")

BUILDERS = {"gemma2": build_tiny_gemma2, "gemma3": build_tiny_gemma3, "llama": build_tiny_llama}
BLOCK_NORMS = {"gemma2": GEMMA_BLOCK_NORMS, "gemma3": GEMMA_BLOCK_NORMS, "llama": LLAMA_BLOCK_NORMS}


def residual_norm_names(prefix: str, num_layers: int, block_norms: tuple[str, ...]) -> set[str]:
    return {f"{prefix}.norm"} | {
        f"{prefix}.layers.{i}.{norm}" for i in range(num_layers) for norm in block_norms
    }


@pytest.fixture(scope="module")
def input_ids_Int_1S() -> t.Tensor:
    return random_tiny_input_ids()


@pytest.fixture(scope="module", params=list(BUILDERS))
def family_and_model(request):
    return request.param, BUILDERS[request.param]()


### 1. FORWARD VALUES


def test_detach_only_rules_are_bit_exact(family_and_model, input_ids_Int_1S):
    _, model = family_and_model
    stock_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    with apply_lrp_rules(model, DETACH_ONLY_RULES):
        patched_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    assert t.equal(stock_BSN, patched_BSN)


def test_full_rules_value_close_up_to_activation_kernel_dust(family_and_model, input_ids_Int_1S):
    _, model = family_and_model
    stock_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    with apply_lrp_rules(model, FULL_RULES):
        patched_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    assert t.allclose(stock_BSN, patched_BSN, rtol=1e-4, atol=1e-5)


def test_context_exit_restores_stock_bit_exact(family_and_model, input_ids_Int_1S):
    _, model = family_and_model
    stock_BSN = last_hidden_state_BSN(model, input_ids_Int_1S)
    with apply_lrp_rules(model, FULL_RULES):
        pass
    assert t.equal(stock_BSN, last_hidden_state_BSN(model, input_ids_Int_1S))
    assert "forward" not in model.model.layers[0].mlp.__dict__
    assert "forward" not in model.model.layers[0].input_layernorm.__dict__


def test_rmsnorm_patchers_are_bit_exact_in_bf16_with_non_unit_weights(family_and_model):
    # bf16 is where the cast order decides the bits: Gemma applies (1 + w) in fp32
    # before type_as, Llama applies w after the downcast.
    _, model = family_and_model
    rmsnorm = model.model.layers[0].post_attention_layernorm
    generator = t.Generator().manual_seed(7)
    original_weight = rmsnorm.weight.detach().clone()
    with t.no_grad():
        rmsnorm.weight.copy_(t.rand(TINY_D_MODEL, generator=generator) * 2 - 0.5)
    try:
        x_SN = (t.randn(9, TINY_D_MODEL, generator=generator) * 4).to(t.bfloat16)
        stock_SN = rmsnorm(x_SN)
        with apply_lrp_rules(model, LrpRuleConfig(ln_rule=True)):
            patched_SN = rmsnorm(x_SN)
        assert patched_SN.dtype == stock_SN.dtype and t.equal(stock_SN, patched_SN)
    finally:
        with t.no_grad():
            rmsnorm.weight.copy_(original_weight)


### 2. WHICH MODULES ARE PATCHED


def test_patch_report_covers_residual_norms_and_mlps_not_attention_norms(family_and_model):
    family, model = family_and_model
    with apply_lrp_rules(model, FULL_RULES) as report:
        pass
    num_layers = len(model.model.layers)
    assert set(report.ln_rule) == residual_norm_names("model", num_layers, BLOCK_NORMS[family])
    assert set(report.mlp_rule) == {f"model.layers.{i}.mlp" for i in range(num_layers)}
    assert not any(is_attention_internal_norm(name) for name in report.ln_rule)
    if family == "gemma3":
        attention = model.model.layers[0].self_attn
        assert type(attention.q_norm).__name__ == "Gemma3RMSNorm"


def test_gemma3_multimodal_wrapper_patches_only_the_text_decoder():
    # gemma-3-4b and larger load as Gemma3ForConditionalGeneration. The projector's
    # mm_soft_emb_norm is a Gemma3RMSNorm the text forward never runs: it must be
    # skipped like the vision tower, not patched.
    wrapper = build_tiny_gemma3_multimodal()
    assert is_multimodal_tower_module("model.multi_modal_projector.mm_soft_emb_norm")
    input_ids_Int_1S = random_tiny_input_ids()
    decoder = wrapper.model.language_model
    with t.no_grad():
        stock_BSN = decoder(input_ids=input_ids_Int_1S, use_cache=False).last_hidden_state
    with apply_lrp_rules(wrapper, FULL_RULES) as report:
        with t.no_grad():
            patched_BSN = decoder(input_ids=input_ids_Int_1S, use_cache=False).last_hidden_state
    num_layers = len(decoder.layers)
    prefix = "model.language_model"
    assert set(report.ln_rule) == residual_norm_names(prefix, num_layers, GEMMA_BLOCK_NORMS)
    assert set(report.mlp_rule) == {f"{prefix}.layers.{i}.mlp" for i in range(num_layers)}
    for names in report.patched_names().values():
        for name in names:
            assert not is_multimodal_tower_module(name)
    assert t.allclose(stock_BSN, patched_BSN, rtol=1e-4, atol=1e-5)


### 3. GRADIENTS


def test_ln_rule_gradient_is_fixed_diagonal_scale(family_and_model):
    family, model = family_and_model
    rmsnorm = model.model.norm
    generator = t.Generator().manual_seed(2)
    x_SN = t.randn(5, TINY_D_MODEL, generator=generator, requires_grad=True)
    cotangent_SN = t.randn(5, TINY_D_MODEL, generator=generator)

    with apply_lrp_rules(model, LrpRuleConfig(ln_rule=True)):
        (patched_grad_SN,) = t.autograd.grad(rmsnorm(x_SN), x_SN, cotangent_SN)

    eps = getattr(rmsnorm, "eps", None) or rmsnorm.variance_epsilon
    scale_S1 = t.rsqrt(x_SN.detach().pow(2).mean(-1, keepdim=True) + eps)
    weight_N = rmsnorm.weight if family == "llama" else 1.0 + rmsnorm.weight
    expected_grad_SN = cotangent_SN * weight_N * scale_S1
    assert t.allclose(patched_grad_SN, expected_grad_SN, rtol=1e-5, atol=1e-7)

    (stock_grad_SN,) = t.autograd.grad(rmsnorm(x_SN), x_SN, cotangent_SN)
    assert not t.allclose(patched_grad_SN, stock_grad_SN, rtol=1e-3, atol=1e-5)


def test_half_rule_halves_the_mlp_gradient(family_and_model):
    _, model = family_and_model
    mlp = model.model.layers[0].mlp
    generator = t.Generator().manual_seed(4)
    x_SN = t.randn(5, TINY_D_MODEL, generator=generator, requires_grad=True)
    cotangent_SN = t.randn(5, TINY_D_MODEL, generator=generator)
    (stock_grad_SN,) = t.autograd.grad(mlp(x_SN), x_SN, cotangent_SN)
    with apply_lrp_rules(model, LrpRuleConfig(half_rule=True)):
        (patched_grad_SN,) = t.autograd.grad(mlp(x_SN), x_SN, cotangent_SN)
    assert t.allclose(patched_grad_SN, 0.5 * stock_grad_SN, rtol=1e-6, atol=1e-7)
