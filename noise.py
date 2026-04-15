"""
noise.py — Bit-Flip Noise Model & Syndrome Computation
=======================================================
Under the i.i.d. bit-flip (Pauli-X) noise model each physical qubit
independently flips with probability p.

X errors are detected by Z stabilizers, so we work with H_Z throughout.
"""

import numpy as np


def sample_bit_flip(n: int, p: float, n_samples: int,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Sample i.i.d. bit-flip error patterns.

    Parameters
    ----------
    n         : number of physical qubits (72 for [[72,12,6]])
    p         : single-qubit error probability
    n_samples : batch size
    rng       : optional numpy Generator for reproducibility

    Returns
    -------
    errors : np.uint8 array of shape (n_samples, n)
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.binomial(1, p, size=(n_samples, n)).astype(np.uint8)


def compute_syndrome(H_Z: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """
    Compute Z-stabilizer syndrome for a batch of error patterns.

    s = H_Z · e  mod 2

    Parameters
    ----------
    H_Z    : (n_checks, n_qubits) uint8 parity-check matrix
    errors : (batch, n_qubits) uint8 error array

    Returns
    -------
    syndromes : (batch, n_checks) uint8 array
    """
    return (errors.astype(np.int32) @ H_Z.T.astype(np.int32) % 2).astype(np.uint8)


def is_logical_failure(H_X: np.ndarray, H_Z: np.ndarray,
                       residual: np.ndarray) -> np.ndarray:
    """
    Determine if each residual error  r = e ⊕ ê  constitutes a logical failure.

    A residual is a *trivial* correction if it is in the row space of H_Z
    (i.e. it is a stabilizer).  It is a *logical failure* if it is in the
    kernel of H_X but NOT in the row space of H_Z.

    For this course report we use the simpler proxy:
        failure  ←→  r ≠ 0  and  H_X · r = 0  (mod 2)
    i.e. the residual commutes with all X stabilizers but is non-trivial.

    Parameters
    ----------
    H_X      : (n_checks, n_qubits) X parity-check matrix
    H_Z      : (n_checks, n_qubits) Z parity-check matrix  (unused here but
               kept for future use)
    residual : (batch, n_qubits) uint8 array of r = e ⊕ ê

    Returns
    -------
    failures : (batch,) bool array,  True = logical failure
    """
    # Check if residual is in kernel of H_X  (commutes with X stabilizers)
    hx_r = (residual.astype(np.int32) @ H_X.T.astype(np.int32)) % 2  # (batch, n_checks)
    in_kernel = np.all(hx_r == 0, axis=1)           # (batch,)
    non_trivial = np.any(residual != 0, axis=1)      # (batch,)
    return in_kernel & non_trivial                   # logical failure


# ─── Quick self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from construct import build_bb_72_12_6

    H_X, H_Z, *_ = build_bb_72_12_6()
    rng = np.random.default_rng(42)

    p = 0.05
    errors = sample_bit_flip(72, p, n_samples=10_000, rng=rng)
    syndromes = compute_syndrome(H_Z, errors)

    print(f"Error rate (empirical) : {errors.mean():.4f}  (expected ≈ {p})")
    print(f"Fraction trivial synd  : {(syndromes.sum(axis=1)==0).mean():.4f}")

    # Perfect decoder (knows true e) should have 0 logical failures
    residual_zero = np.zeros_like(errors)
    failures = is_logical_failure(H_X, H_Z, residual_zero)
    print(f"Logical failures (perfect decoder) : {failures.sum()}  (expected 0)")
    print("noise.py  ✓")
