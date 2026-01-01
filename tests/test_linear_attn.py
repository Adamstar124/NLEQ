import torch

from models.blocks.linear_attn import LinearAttentionMemory


def test_linear_attn_shapes():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    block = LinearAttentionMemory(dim=8, dim_qk=4, dim_v=6)
    y, state = block(x, return_state=True)
    assert y.shape == (2, 5, 6)
    assert state.shape == (2, 6, 4)


def test_linear_attn_backward():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8, requires_grad=True)
    block = LinearAttentionMemory(dim=8, dim_qk=4, dim_v=6)
    y = block(x)
    loss = y.sum()
    loss.backward()

    assert block.w_q.weight.grad is not None
    assert block.w_k.weight.grad is not None
    assert block.w_v.weight.grad is not None
    assert block.m0.grad is not None
