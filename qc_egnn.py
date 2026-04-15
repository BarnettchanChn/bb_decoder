"""
decoders/qc_egnn.py — Quasi-Cyclic Equivariant GNN Decoder  (本文方法)
======================================================================
Core innovation
---------------
BB codes are defined over Z_l × Z_m, and their Tanner graphs inherit a
quasi-cyclic (QC) symmetry: shifting all node labels by any group element
(Δi, Δj) ∈ Z_l × Z_m maps the graph to itself.

This symmetry partitions the edge set into *orbits*: two edges belong to
the same orbit iff they are related by a group shift.  For H_Z = [B^T|A^T]
built from polynomials with 3 terms each, there are exactly **6 orbits**
(one per polynomial monomial).

QC-EGNN exploits this by using **orbit-specific message MLPs**: edges
within the same orbit share the same weight matrices, while edges in
different orbits use different weights.  This achieves:

  ✓  Equivariance: f(g·x) = g·f(x)  for all group elements g
  ✓  Parameter efficiency: |params| ∝ 6 × MLP_size  (vs. generic GNN)
  ✓  Inductive bias matching the algebraic code structure

The overall message-passing schedule is identical to GenericGNNDecoder;
only the message MLPs are replaced by orbit-indexed versions.
"""

import torch
import torch.nn as nn
import numpy as np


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


class QCEquivariantGNNDecoder(nn.Module):
    """
    Quasi-Cyclic Equivariant GNN Decoder.

    Parameters
    ----------
    n_var        : number of variable nodes (72)
    n_check      : number of check nodes (36)
    edge_index   : (2, n_edges) int64 tensor  [row=check, col=var]
    orbit_ids    : (n_edges,)   int64 tensor  ∈ {0,…,n_orbits−1}
    n_orbits     : number of distinct edge orbits (6 for [[72,12,6]])
    hidden_dim   : latent dimension d
    n_rounds     : message-passing rounds T
    """

    def __init__(self,
                 n_var: int,
                 n_check: int,
                 edge_index: torch.Tensor,
                 orbit_ids: torch.Tensor,
                 n_orbits: int = 6,
                 hidden_dim: int = 64,
                 n_rounds: int = 5):
        super().__init__()
        self.n_var     = n_var
        self.n_check   = n_check
        self.n_rounds  = n_rounds
        self.n_orbits  = n_orbits
        self.d         = hidden_dim
        self.n_edges   = edge_index.shape[1]

        self.register_buffer("chk_idx",   edge_index[0])   # (E,)
        self.register_buffer("var_idx",   edge_index[1])   # (E,)
        self.register_buffer("orbit_ids", orbit_ids)       # (E,)

        # Pre-compute per-orbit edge masks (stored as buffer lists)
        # We use a plain Python list — not nn.ModuleList — for masks.
        self._orbit_masks = None  # built lazily in forward()

        # ── Modules ────────────────────────────────────────────────────────────
        self.check_init = nn.Linear(1, hidden_dim)

        # Orbit-specific message functions: one MLP per orbit per direction
        self.msg_v2c_orbits = nn.ModuleList(
            [MLP(hidden_dim, hidden_dim, hidden_dim) for _ in range(n_orbits)]
        )
        self.msg_c2v_orbits = nn.ModuleList(
            [MLP(hidden_dim, hidden_dim, hidden_dim) for _ in range(n_orbits)]
        )

        # Shared node-update GRUs (the update rule is orbit-agnostic)
        self.gru_check = nn.GRUCell(hidden_dim, hidden_dim)
        self.gru_var   = nn.GRUCell(hidden_dim, hidden_dim)

        self.readout = nn.Linear(hidden_dim, 1)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_orbit_masks(self):
        """Lazily build per-orbit boolean masks (cached after first call)."""
        if self._orbit_masks is None:
            self._orbit_masks = [
                (self.orbit_ids == k) for k in range(self.n_orbits)
            ]
        return self._orbit_masks

    def _scatter_add(self, msgs, idx, n_nodes):
        """(B, E, d) → (B, n_nodes, d) via scatter-add."""
        B, E, d = msgs.shape
        out = msgs.new_zeros(B, n_nodes, d)
        out.scatter_add_(1, idx.view(1, E, 1).expand(B, E, d), msgs)
        return out

    # ── Equivariant message computation ──────────────────────────────────────

    def _orbit_messages(self, h_src: torch.Tensor,
                        src_idx: torch.Tensor,
                        mlp_list: nn.ModuleList) -> torch.Tensor:
        """
        Compute edge messages using orbit-specific MLPs.

        For each orbit k, gather source features for edges in orbit k,
        apply mlp_list[k], and write results back to the edge tensor.

        Parameters
        ----------
        h_src   : (B, n_src, d)  source node hidden states
        src_idx : (E,)           which source node each edge originates from
        mlp_list: orbit-indexed MLPs

        Returns
        -------
        msgs : (B, E, d)
        """
        B   = h_src.shape[0]
        d   = self.d
        dev = h_src.device

        msgs  = h_src.new_zeros(B, self.n_edges, d)
        masks = self._get_orbit_masks()

        for k, (mask, mlp) in enumerate(zip(masks, mlp_list)):
            if not mask.any():
                continue
            edge_feat = h_src[:, src_idx[mask], :]      # (B, |orbit_k|, d)
            B_, e_k, _ = edge_feat.shape
            out = mlp(edge_feat.reshape(B_ * e_k, d)).reshape(B_, e_k, d)
            msgs[:, mask, :] = out

        return msgs

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, syndrome: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        syndrome : (B, n_check) float tensor

        Returns
        -------
        logits   : (B, n_var) float tensor
        """
        B   = syndrome.shape[0]
        d   = self.d
        dev = syndrome.device

        h_c = self.check_init(syndrome.unsqueeze(-1))       # (B, n_check, d)
        h_v = torch.zeros(B, self.n_var, d, device=dev)

        for _ in range(self.n_rounds):

            # ── Variable → Check  (orbit-equivariant) ─────────────────────────
            m_v2c = self._orbit_messages(h_v, self.var_idx, self.msg_v2c_orbits)
            agg_c = self._scatter_add(m_v2c, self.chk_idx, self.n_check)
            h_c   = self.gru_check(
                agg_c.reshape(B * self.n_check, d),
                h_c.reshape(B * self.n_check, d),
            ).reshape(B, self.n_check, d)

            # ── Check → Variable  (orbit-equivariant) ─────────────────────────
            m_c2v = self._orbit_messages(h_c, self.chk_idx, self.msg_c2v_orbits)
            agg_v = self._scatter_add(m_c2v, self.var_idx, self.n_var)
            h_v   = self.gru_var(
                agg_v.reshape(B * self.n_var, d),
                h_v.reshape(B * self.n_var, d),
            ).reshape(B, self.n_var, d)

        return self.readout(h_v).squeeze(-1)                # (B, n_var)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
