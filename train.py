"""
train.py — Training Script for GNN and QC-EGNN Decoders
=========================================================
Both decoders are trained under supervised learning:
  input  : syndrome  s = H_Z e mod 2   (binary vector)
  target : error pattern  e            (binary vector)
  loss   : Binary Cross-Entropy on per-qubit predictions

Training data is generated on-the-fly (no stored dataset needed).
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from construct import (build_bb_72_12_6, get_tanner_graph, get_orbit_labels)
from noise     import sample_bit_flip, compute_syndrome
from decoders.gnn     import GenericGNNDecoder
from decoders.qc_egnn import QCEquivariantGNNDecoder


# ─── Training helpers ─────────────────────────────────────────────────────────

def generate_batch(H_Z, n, p_train, batch_size, rng, device):
    """Sample a batch of (syndrome, error) pairs as float tensors."""
    errors    = sample_bit_flip(n, p_train, batch_size, rng)           # (B, n)
    syndromes = compute_syndrome(H_Z, errors)                           # (B, 36)
    syn_t  = torch.tensor(syndromes, dtype=torch.float32, device=device)
    err_t  = torch.tensor(errors,    dtype=torch.float32, device=device)
    return syn_t, err_t


def train_one_model(model, model_name, H_Z, n,
                    p_train=0.05,
                    n_epochs=60,
                    batches_per_epoch=120,
                    batch_size=256,
                    lr=1e-3,
                    device="cpu",
                    seed=42):
    """
    Train a GNN-based decoder.

    Returns
    -------
    loss_history : list of per-epoch average training losses
    """
    rng       = np.random.default_rng(seed)
    model     = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.BCEWithLogitsLoss()

    loss_history = []
    t0 = time.time()

    print(f"\n{'─'*60}")
    print(f"  Training : {model_name}  ({model.count_parameters():,} parameters)")
    print(f"{'─'*60}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss = 0.0

        for _ in range(batches_per_epoch):
            syn_t, err_t = generate_batch(H_Z, n, p_train, batch_size, rng, device)
            optimizer.zero_grad()
            logits = model(syn_t)                    # (B, n_var)
            loss   = criterion(logits, err_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / batches_per_epoch
        loss_history.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{n_epochs}  |  loss = {avg_loss:.4f}  |  "
                  f"elapsed {elapsed:.0f}s")

    print(f"  Done.  Total time: {time.time()-t0:.1f}s")
    return loss_history


# ─── Main entry ───────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Build code ────────────────────────────────────────────────────────────
    H_X, H_Z, A, B, a_terms, b_terms, l, m = build_bb_72_12_6()
    n_var, n_check = 72, 36

    edges, edge_arr = get_tanner_graph(H_Z)
    orbit_labels    = get_orbit_labels(H_Z, a_terms, b_terms, l, m)

    # Convert to tensors
    edge_index  = torch.tensor(edge_arr.T, dtype=torch.long)           # (2, E)
    orbit_ids   = torch.tensor(
        [orbit_labels[(int(edge_arr[i,0]), int(edge_arr[i,1]))]
         for i in range(len(edges))],
        dtype=torch.long
    )

    print(f"n_var={n_var}, n_check={n_check}, n_edges={edge_index.shape[1]}")
    print(f"Orbit distribution: "
          f"{ {k: (orbit_ids==k).sum().item() for k in range(6)} }")

    # ── Shared hyper-parameters ───────────────────────────────────────────────
    HIDDEN_DIM = 64
    N_ROUNDS   = 5
    P_TRAIN    = 0.05

    # ── Generic GNN ───────────────────────────────────────────────────────────
    gnn_model = GenericGNNDecoder(
        n_var=n_var, n_check=n_check,
        edge_index=edge_index,
        hidden_dim=HIDDEN_DIM, n_rounds=N_ROUNDS,
    )
    gnn_loss = train_one_model(
        gnn_model, "Generic GNN", H_Z, n_var,
        p_train=P_TRAIN, device=device,
    )
    torch.save(gnn_model.state_dict(), "gnn_weights.pt")
    np.save("gnn_loss_history.npy", np.array(gnn_loss))

    # ── QC-EGNN ───────────────────────────────────────────────────────────────
    qcgnn_model = QCEquivariantGNNDecoder(
        n_var=n_var, n_check=n_check,
        edge_index=edge_index, orbit_ids=orbit_ids,
        n_orbits=6, hidden_dim=HIDDEN_DIM, n_rounds=N_ROUNDS,
    )
    qcgnn_loss = train_one_model(
        qcgnn_model, "QC-EGNN (proposed)", H_Z, n_var,
        p_train=P_TRAIN, device=device,
    )
    torch.save(qcgnn_model.state_dict(), "qcgnn_weights.pt")
    np.save("qcgnn_loss_history.npy", np.array(qcgnn_loss))

    print("\n✓  Weights saved:  gnn_weights.pt  /  qcgnn_weights.pt")
    print("   Run  evaluate.py  to generate result plots.")


if __name__ == "__main__":
    main()
