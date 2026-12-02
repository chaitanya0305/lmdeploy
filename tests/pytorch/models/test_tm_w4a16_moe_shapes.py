# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Shape contracts for MoE blocks with singleton-plane W4A16 outputs."""

import torch
from torch import nn

from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2MoE
from lmdeploy.pytorch.models.qwen3_next import Qwen3NextSparseMoeBlock


class _DeepseekGate(nn.Module):

    def forward(self, hidden_states, routed_experts=None):
        tokens = hidden_states.shape[0]
        return torch.ones(tokens, 1), torch.zeros(tokens, 1, dtype=torch.long)


class _QwenGate(nn.Module):

    def forward(self, hidden_states):
        return torch.zeros(hidden_states.shape[0], 1)


class _TopK(nn.Module):

    def forward(self, router_logits):
        tokens = router_logits.shape[0]
        return torch.ones(tokens, 1), torch.zeros(tokens, 1, dtype=torch.long)


class _Experts(nn.Module):

    def forward(self, hidden_states, topk_weights, topk_ids):
        return torch.full_like(hidden_states, 3)


class _SharedExpert(nn.Module):

    def forward(self, hidden_states):
        return torch.full_like(hidden_states, 4).unsqueeze(0)


class _SharedGate(nn.Module):

    def forward(self, hidden_states):
        return torch.zeros(hidden_states.shape[0], 1)


def _bare(module_type):
    module = module_type.__new__(module_type)
    nn.Module.__init__(module)
    module.experts = _Experts()
    return module


def test_deepseek_moe_normalizes_singleton_shared_expert_plane():
    moe = _bare(DeepseekV2MoE)
    moe.gate = _DeepseekGate()
    moe.shared_experts = _SharedExpert()
    moe.layer_idx = 0
    moe._all_reduce_shared_experts = False
    moe._all_reduce = False

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, 7))


def test_qwen3_next_moe_normalizes_singleton_shared_expert_plane():
    moe = _bare(Qwen3NextSparseMoeBlock)
    moe.gate = _QwenGate()
    moe.softmax_topk = _TopK()
    moe.shared_expert = _SharedExpert()
    moe.shared_expert_gate = _SharedGate()
    moe._all_reduce = False

    output = moe(torch.zeros(2, 3, 4))

    assert output.shape == (2, 3, 4)
    torch.testing.assert_close(output, torch.full_like(output, 5))
