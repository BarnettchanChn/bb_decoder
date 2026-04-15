"""
evaluate.py — Evaluation & Plotting
=====================================
Evaluates all three decoders (BP, Generic GNN, QC-EGNN) across a range
of physical error rates and produces the figures needed for the report:

  Figure 1: Logical Failure Rate vs Physical Error Rate
  Figure 2: Training Loss Curves
  Figure 3: Parameter Count Comparison (bar chart)
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from construct       import (build_bb_72_12_6, get_tanner_graph, get_orbit_labels)
from noise           import sample_bit_flip, compute_syndrome, is_logical_failure
from decoders.bp     import BeliefPropagationDecoder
from decoders.gnn    import GenericGNNDecoder
from decoders.qc_egnn import QCEquivariantGNNDecoder


# ─── Helpers ──────────────────────────────────────────────────────────────────

def logical_failure_rate(H_X, H_Z, model_or_bp, p_list,
                         n_samples=3000, batch_size=256,
                         device="cpu", is_bp=False,
                         rng=None):
    """
    Estimate logical failure rate at each p in p_list.

    Returns
    -------
    lfr : np.ndarray of shape (len(p_list),)
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = H_Z.shape[1]
    lfr = []

    for p in p_list:
        failures = 0
        total    = 0
        remaining = n_samples

        while remaining > 0:
            bs = min(batch_size, remaining)
            errors    = sample_bit_flip(n, p, bs, rng)
            syndromes = compute_syndrome(H_Z, errors)

            if is_bp:
                estimates = model_or_bp.decode_batch(syndromes, p)
            else:
                model_or_bp.eval()
                with torch.no_grad():
                    syn_t  = torch.tensor(syndromes, dtype=torch.float32, device=device)
                    logits = model_or_bp(syn_t)
                    estimates = (logits > 0).cpu().numpy().astype(np.uint8)

            residual = (errors ^ estimates)
            fail     = is_logical_failure(H_X, H_Z, residual)
            failures += fail.sum()
            total    += bs
            remaining -= bs

        lfr.append(failures / total)
        print(f"  p = {p:.3f}  →  LFR = {failures/total:.4f}  ({failures}/{total})")

    return np.array(lfr)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("figures", exist_ok=True)

    # ── Build code & graph ───────────────────────────────────────────────────
    H_X, H_Z, A, B, a_terms, b_terms, l, m = build_bb_72_12_6()
    n_var, n_check = 72, 36

    edges, edge_arr = get_tanner_graph(H_Z)
    orbit_labels    = get_orbit_labels(H_Z, a_terms, b_terms, l, m)

    edge_index = torch.tensor(edge_arr.T, dtype=torch.long)
    orbit_ids  = torch.tensor(
        [orbit_labels[(int(edge_arr[i,0]), int(edge_arr[i,1]))]
         for i in range(len(edges))], dtype=torch.long
    )

    HIDDEN_DIM = 64
    N_ROUNDS   = 5

    # ── Instantiate models ───────────────────────────────────────────────────
    bp_decoder = BeliefPropagationDecoder(H_Z, n_iter=50)

    gnn_model = GenericGNNDecoder(
        n_var=n_var, n_check=n_check,
        edge_index=edge_index,
        hidden_dim=HIDDEN_DIM, n_rounds=N_ROUNDS,
    ).to(device)

    qcgnn_model = QCEquivariantGNNDecoder(
        n_var=n_var, n_check=n_check,
        edge_index=edge_index, orbit_ids=orbit_ids,
        n_orbits=6, hidden_dim=HIDDEN_DIM, n_rounds=N_ROUNDS,
    ).to(device)

    # Load trained weights (if available)
    for path, mdl, name in [("gnn_weights.pt", gnn_model, "GNN"),
                             ("qcgnn_weights.pt", qcgnn_model, "QC-EGNN")]:
        if os.path.exists(path):
            mdl.load_state_dict(torch.load(path, map_location=device))
            print(f"✓  Loaded {name} weights from {path}")
        else:
            print(f"⚠  {path} not found — evaluating untrained {name} (run train.py first)")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    p_list = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]
    rng    = np.random.default_rng(1234)

    print("\n── Belief Propagation ──────────────────────────────────────────")
    lfr_bp = logical_failure_rate(H_X, H_Z, bp_decoder, p_list,
                                  n_samples=2000, rng=rng, is_bp=True)

    print("\n── Generic GNN ─────────────────────────────────────────────────")
    lfr_gnn = logical_failure_rate(H_X, H_Z, gnn_model, p_list,
                                   n_samples=2000, rng=rng, device=device)

    print("\n── QC-EGNN (proposed) ──────────────────────────────────────────")
    lfr_qcgnn = logical_failure_rate(H_X, H_Z, qcgnn_model, p_list,
                                     n_samples=2000, rng=rng, device=device)

    np.save("results_lfr.npy",
            {"p": p_list, "bp": lfr_bp, "gnn": lfr_gnn, "qcgnn": lfr_qcgnn})

    # ── Figure 1: Logical Failure Rate ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(p_list, lfr_bp,    "s--", color="#e74c3c", label="BP (50 iter)", linewidth=1.8)
    ax.semilogy(p_list, lfr_gnn,   "o-",  color="#3498db", label="Generic GNN", linewidth=1.8)
    ax.semilogy(p_list, lfr_qcgnn, "^-",  color="#2ecc71", label="QC-EGNN (ours)", linewidth=2.2)

    ax.set_xlabel("Physical Error Rate $p$", fontsize=13)
    ax.set_ylabel("Logical Failure Rate", fontsize=13)
    ax.set_title("[[72,12,6]] BB Code — Bit-Flip Noise", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    plt.tight_layout()
    plt.savefig("figures/fig1_logical_failure_rate.pdf", dpi=200)
    plt.savefig("figures/fig1_logical_failure_rate.png", dpi=200)
    print("\n✓  Saved figures/fig1_logical_failure_rate.pdf")

    # ── Figure 2: Training Loss Curves ───────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    for path, color, label in [
        ("gnn_loss_history.npy",   "#3498db", "Generic GNN"),
        ("qcgnn_loss_history.npy", "#2ecc71", "QC-EGNN (ours)"),
    ]:
        if os.path.exists(path):
            hist = np.load(path)
            ax2.plot(range(1, len(hist)+1), hist, label=label, color=color, linewidth=1.8)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("BCE Loss", fontsize=12)
    ax2.set_title("Training Loss Curves", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig2_training_loss.pdf", dpi=200)
    plt.savefig("figures/fig2_training_loss.png", dpi=200)
    print("✓  Saved figures/fig2_training_loss.pdf")

    # ── Figure 3: Parameter Count ─────────────────────────────────────────────
    params_gnn   = gnn_model.count_parameters()
    params_qcgnn = qcgnn_model.count_parameters()
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    bars = ax3.bar(["Generic GNN", "QC-EGNN\n(proposed)"],
                   [params_gnn, params_qcgnn],
                   color=["#3498db", "#2ecc71"], width=0.4)
    for bar, val in zip(bars, [params_gnn, params_qcgnn]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f"{val:,}", ha="center", va="bottom", fontsize=10)
    ax3.set_ylabel("Trainable Parameters", fontsize=12)
    ax3.set_title("Parameter Efficiency", fontsize=12)
    ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
    ax3.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig3_parameter_count.pdf", dpi=200)
    plt.savefig("figures/fig3_parameter_count.png", dpi=200)
    print("✓  Saved figures/fig3_parameter_count.pdf")

    # ── Summary Table ─────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  SUMMARY — Logical Failure Rate at p=0.05")
    idx = p_list.index(0.06) if 0.06 in p_list else 2
    print(f"  BP decoder      : {lfr_bp[idx]:.4f}")
    print(f"  Generic GNN     : {lfr_gnn[idx]:.4f}   ({params_gnn:,} params)")
    print(f"  QC-EGNN (ours)  : {lfr_qcgnn[idx]:.4f}   ({params_qcgnn:,} params)")
    print("═"*60)


if __name__ == "__main__":
    main()
