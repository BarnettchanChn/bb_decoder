"""
decoders/gnn.py — Generic Graph Neural Network Decoder
=======================================================
A message-passing neural network decoder that treats the Tanner graph
as a generic graph — no quasi-cyclic structure is exploited.

Architecture  (T rounds of bidirectional message passing):
  ┌─ Initialise ─────────────────────────────────────────────────────────────┐
  │  h_v^0   = 0  ∈ ℝ^d    (variable nodes: no initial channel information) │
  │  h_c^0   = W_s · s_c   (check nodes seeded from syndrome bit)           │
  └──────────────────────────────────────────────────────────────────────────┘
  For t = 0 … T−1:
    m_{v→c} = MLP_vc( h_v^t )                  shared single MLP
    h_c^{t+1} = GRU_c( h_c^t,  Σ_{v∈N(c)} m_{v→c} )

    m_{c→v} = MLP_cv( h_c^{t+1} )              shared single MLP
    h_v^{t+1} = GRU_v( h_v^t,  Σ_{c∈N(v)} m_{c→v} )

  Output:  logit_v = Linear( h_v^T ),   loss = BCE( σ(logit), e )
"""

import torch
import torch.nn as nn
import numpy as np


# ─── MLP helper ───────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ─── Generic GNN Decoder ──────────────────────────────────────────────────────

class GenericGNNDecoder(nn.Module):
    """
    Parameters
    ----------
    n_var      : number of variable nodes (72)
    n_check    : number of check nodes (36)
    edge_index : (2, n_edges) int64 tensor  [row = check, col = var]
    hidden_dim : latent dimension d (default 64)
    n_rounds   : message-passing rounds T (default 5)
    """

    def __init__(self,
                 n_var: int,
                 n_check: int,
                 edge_index: torch.Tensor,
                 hidden_dim: int = 64,
                 n_rounds: int = 5):
        super().__init__()
        self.n_var      = n_var
        self.n_check    = n_check
        self.n_rounds   = n_rounds
        self.d          = hidden_dim

        # edge_index: row=check, col=var
        self.register_buffer("chk_idx", edge_index[0])   # (E,)
        self.register_buffer("var_idx", edge_index[1])   # (E,)
        self.n_edges = edge_index.shape[1]

        # ── Modules ────────────────────────────────────────────────────────────
        self.check_init = nn.Linear(1, hidden_dim)        # syndrome bit → h_c^0

        self.msg_v2c    = MLP(hidden_dim, hidden_dim, hidden_dim)
        self.msg_c2v    = MLP(hidden_dim, hidden_dim, hidden_dim)

        self.gru_check  = nn.GRUCell(hidden_dim, hidden_dim)
        self.gru_var    = nn.GRUCell(hidden_dim, hidden_dim)

        self.readout    = nn.Linear(hidden_dim, 1)        # → logit per variable

    # ── Internal scatter-add helper ───────────────────────────────────────────

    def _scatter_add(self, msgs, idx, n_nodes):
        """Sum messages by destination index. (batch, E, d) → (batch, n_nodes, d)"""
        B, E, d = msgs.shape
        out = msgs.new_zeros(B, n_nodes, d)
        idx_exp = idx.view(1, E, 1).expand(B, E, d)
        out.scatter_add_(1, idx_exp, msgs)
        return out

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, syndrome: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        syndrome : (batch, n_check) float tensor  ∈ {0, 1}

        Returns
        -------
        logits   : (batch, n_var) float tensor  (positive = predict error=1)
        """
        B    = syndrome.shape[0]
        d    = self.d
        dev  = syndrome.device

        # Initialise hidden states
        h_c = self.check_init(syndrome.unsqueeze(-1))           # (B, n_check, d)
        h_v = torch.zeros(B, self.n_var, d, device=dev)         # (B, n_var,   d)

        for _ in range(self.n_rounds):

            # ── Variable → Check ──────────────────────────────────────────────
            # Gather variable states for each edge
            src_v  = h_v[:, self.var_idx, :]                    # (B, E, d)
            m_v2c  = self.msg_v2c(src_v)                        # (B, E, d)
            agg_c  = self._scatter_add(m_v2c, self.chk_idx, self.n_check)  # (B, n_check, d)

            # Update check nodes
            h_c = self.gru_check(
                agg_c.reshape(B * self.n_check, d),
                h_c.reshape(B * self.n_check, d),
            ).reshape(B, self.n_check, d)

            # ── Check → Variable ──────────────────────────────────────────────
            src_c  = h_c[:, self.chk_idx, :]                    # (B, E, d)
            m_c2v  = self.msg_c2v(src_c)                        # (B, E, d)
            agg_v  = self._scatter_add(m_c2v, self.var_idx, self.n_var)    # (B, n_var, d)

            # Update variable nodes
            h_v = self.gru_var(
                agg_v.reshape(B * self.n_var, d),
                h_v.reshape(B * self.n_var, d),
            ).reshape(B, self.n_var, d)

        return self.readout(h_v).squeeze(-1)                     # (B, n_var)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
