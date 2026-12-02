# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Packed W4A16 loading contracts for DeepSeek MLA rotary channels."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2ForCausalLM


def _pack_u4(values):
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return ((values.reshape(*values.shape[:-1], -1, 8).to(torch.int64) << shifts).sum(-1)).to(torch.int32)


def _unpack_u4(values):
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return ((values.to(torch.int64).unsqueeze(-1) >> shifts) & 0xF).flatten(-2)


def _rotary_output_indices(num_heads=2, head_dim=16, pe_offset=8):
    indices = torch.arange(num_heads * head_dim).unflatten(0, (num_heads, head_dim))
    pe = indices[:, pe_offset:].unflatten(1, (-1, 2)).transpose(1, 2).flatten(1, 2)
    indices[:, pe_offset:] = pe
    return indices.flatten()


def test_mla_rotary_permutation_follows_packed_output_axis():
    model = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'gptq'})
    mapping = [('q_proj', 16, 8)]
    indices = _rotary_output_indices()

    codes = torch.arange(32, dtype=torch.int64).remainder(16).expand(16, 32).clone()
    packed = _pack_u4(codes)
    scales = torch.arange(64, dtype=torch.float32).reshape(2, 32)

    cases = {
        'layer.q_proj.qweight': packed,
        'layer.q_proj.qzeros': packed[:2].clone(),
        'layer.q_proj.scales': scales,
    }
    for name, loaded in cases.items():
        param = torch.nn.Parameter(torch.empty_like(loaded), requires_grad=False)
        model._load_weight_attention(name, loaded, {name: param}, mapping)
        if name.endswith('.scales'):
            expected = loaded.index_select(-1, indices)
        else:
            expected = _pack_u4(_unpack_u4(loaded).index_select(-1, indices))
        assert torch.equal(param, expected), name


def test_v32_mtp_rotary_permutation_handles_packed_output_axis():
    from lmdeploy.pytorch.models.deepseek_v32_mtp import DeepseekV32MTPModel

    model = DeepseekV32MTPModel.__new__(DeepseekV32MTPModel)
    model.config = SimpleNamespace(quantization_config={'quant_method': 'gptq'})
    model._load_buffers = {}
    indices = _rotary_output_indices()
    codes = torch.arange(32, dtype=torch.int64).remainder(16).expand(16, 32).clone()
    loaded = _pack_u4(codes)
    name = 'model.layers.1.self_attn.q_proj.qweight'
    param = torch.nn.Parameter(torch.empty_like(loaded), requires_grad=False)

    model._load_weight_attention(name, loaded, {name: param}, [('q_proj', 16, 8)])

    expected = _pack_u4(_unpack_u4(loaded).index_select(-1, indices))
    assert torch.equal(param, expected)
