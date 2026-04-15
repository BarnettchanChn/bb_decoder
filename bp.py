"""
decoders/bp.py — Belief Propagation (Sum-Product) Decoder
==========================================================
Standard syndrome-based BP for CSS codes under bit-flip noise.

Algorithm (LLR domain, T iterations):
  Initialise  : λ_v = log((1−p)/p)  for all variable nodes v
                μ_{v→c}^(0) = λ_v

  Check→Var   : μ_{c→v} = (−1)^{s_c}  ·  2 atanh( ∏_{v'≠v} tanh(μ_{v'→c}/2) )

  Var→Check   : μ_{v→c} = λ_v + ∑_{c'≠c} μ_{c'→v}

  Decision    : ê_v = 1  if  λ_v + ∑_c μ_{c→v} < 0

Reference: MacKay, "Information Theory, Inference, and Learning Algorithms"
           (Cambridge UP, 2003) §47.
"""

import numpy as np


def _tanh_product_log(msgs: np.ndarray, exclude_idx: int) -> float:
    """
    Compute 2·atanh( ∏_{i≠exclude_idx} tanh(msgs[i]/2) ) stably.
    """
    eps = 1e-7
    log_abs = np.sum(np.log(np.abs(np.tanh(np.clip(msgs, -20, 20) / 2)) + eps)) \
              - np.log(np.abs(np.tanh(np.clip(msgs[exclude_idx], -20, 20) / 2)) + eps)
    sign = np.prod(np.sign(np.tanh(msgs / 2) + eps)) \
           * np.sign(np.tanh(msgs[exclude_idx] / 2) + eps)
    return float(sign * 2 * np.arctanh(np.clip(np.exp(log_abs), -1 + eps, 1 - eps)))


class BeliefPropagationDecoder:
    """
    Syndrome-based BP decoder for the [[72,12,6]] BB code.

    Parameters
    ----------
    H_Z        : (n_checks, n_qubits) parity-check matrix for Z stabilizers
    n_iter     : number of BP iterations (default 50)
    """

    def __init__(self, H_Z: np.ndarray, n_iter: int = 50):
        self.H_Z = H_Z.astype(np.float64)
        self.n_iter = n_iter
        self.n_checks, self.n_qubits = H_Z.shape

        # Pre-compute neighbourhood lists
        self.var_to_checks = [np.where(H_Z[:, v] == 1)[0] for v in range(self.n_qubits)]
        self.check_to_vars  = [np.where(H_Z[c, :] == 1)[0] for c in range(self.n_checks)]

    def decode(self, syndrome: np.ndarray, p: float) -> np.ndarray:
        """
        Decode a single syndrome vector.

        Parameters
        ----------
        syndrome : (n_checks,) binary array
        p        : physical error probability

        Returns
        -------
        estimate : (n_qubits,) binary array
        """
        eps   = 1e-7
        lam   = np.log((1 - p) / (p + eps))     # channel LLR (same for all qubits)
        s     = syndrome.astype(np.float64)

        # Initialise v→c messages
        msg_vc = np.full((self.n_checks, self.n_qubits), lam)

        for _ in range(self.n_iter):
            # ── Check → Variable ──────────────────────────────────────────────
            msg_cv = np.zeros((self.n_checks, self.n_qubits))
            for c in range(self.n_checks):
                nbrs = self.check_to_vars[c]
                incoming = msg_vc[c, nbrs]          # messages from all neighbours
                tanh_in  = np.tanh(np.clip(incoming, -20, 20) / 2)
                prod_all  = np.prod(tanh_in)
                for v in nbrs:
                    vi = np.where(nbrs == v)[0][0]
                    denom = tanh_in[vi]
                    prod_excl = prod_all / (denom + eps * np.sign(denom + eps) + eps)
                    prod_excl = np.clip(prod_excl, -(1 - eps), 1 - eps)
                    val = 2 * np.arctanh(prod_excl)
                    msg_cv[c, v] = ((-1) ** s[c]) * val

            # ── Variable → Check ──────────────────────────────────────────────
            for v in range(self.n_qubits):
                nbrs = self.var_to_checks[v]
                total_incoming = np.sum(msg_cv[nbrs, v])
                for c in nbrs:
                    msg_vc[c, v] = lam + total_incoming - msg_cv[c, v]

        # ── Hard decision ──────────────────────────────────────────────────────
        total_llr = np.full(self.n_qubits, lam)
        for v in range(self.n_qubits):
            total_llr[v] += np.sum(msg_cv[self.var_to_checks[v], v])

        estimate = (total_llr < 0).astype(np.uint8)
        return estimate

    def decode_batch(self, syndromes: np.ndarray, p: float) -> np.ndarray:
        """Decode a batch of syndromes (slow — pure Python loop)."""
        return np.array([self.decode(syndromes[i], p)
                         for i in range(len(syndromes))], dtype=np.uint8)
