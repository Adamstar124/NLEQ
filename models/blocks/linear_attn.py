import torch
import torch.nn as nn


class LinearAttentionMemory(nn.Module):
    def __init__(self, dim: int, dim_qk: int = None, dim_v: int = None, learnable_m0: bool = True):
        super().__init__()
        self.dim = dim
        self.dim_qk = dim if dim_qk is None else dim_qk
        self.dim_v = dim if dim_v is None else dim_v

        self.w_q = nn.Linear(dim, self.dim_qk, bias=False)
        self.w_k = nn.Linear(dim, self.dim_qk, bias=False)
        self.w_v = nn.Linear(dim, self.dim_v, bias=False)

        if learnable_m0:
            self.m0 = nn.Parameter(torch.zeros(self.dim_v, self.dim_qk))
        else:
            self.register_buffer("m0", torch.zeros(self.dim_v, self.dim_qk))

    def forward(self, x: torch.Tensor, return_state: bool = False):
        """
        x: [B, T, D]
        returns y: [B, T, Dv]
        """
        b, t, _ = x.shape
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        m = self.m0.unsqueeze(0).expand(b, -1, -1).clone()
        ys = []
        for i in range(t):
            k_i = k[:, i, :]
            v_i = v[:, i, :]
            q_i = q[:, i, :]

            m = m + torch.bmm(v_i.unsqueeze(-1), k_i.unsqueeze(1))
            y_i = torch.bmm(m, q_i.unsqueeze(-1)).squeeze(-1)
            ys.append(y_i)

        y = torch.stack(ys, dim=1)
        if return_state:
            return y, m
        return y
