"""
construct.py — [[72,12,6]] Bivariate Bicycle Code Construction
==============================================================
Group  : Z_6 × Z_6
Poly a : x^3 + y + y^2   (a_terms = [(3,0),(0,1),(0,2)])
Poly b : y^3 + x + x^2   (b_terms = [(0,3),(1,0),(2,0)])

CSS code:
  H_X = [A | B]        X stabilizers (detect Z/phase errors)
  H_Z = [B^T | A^T]    Z stabilizers (detect X/bit-flip errors)

Orbit structure of H_Z edges under the Z_6×Z_6 quasi-cyclic symmetry:
  Orbits 0-2  ←  B^T block, indexed by which b-term generated the edge
  Orbits 3-5  ←  A^T block, indexed by which a-term generated the edge
"""

import numpy as np


# ─── Low-level helpers ────────────────────────────────────────────────────────

def _cyclic_matrix(terms: list[tuple], l: int, m: int) -> np.ndarray:
    """
    Build lm×lm binary circulant matrix from polynomial terms.
    M[r, c] = 1  iff  ∃ (di,dj)∈terms  s.t.  c ≡ r + (di,dj)  in Z_l×Z_m.
    """
    n = l * m
    M = np.zeros((n, n), dtype=np.uint8)
    for di, dj in terms:
        for i in range(l):
            for j in range(m):
                r = i * m + j
                M[r, (((i + di) % l) * m + (j + dj) % m)] = 1
    return M


# ─── Main code builder ────────────────────────────────────────────────────────

def build_bb_72_12_6():
    """
    Returns
    -------
    H_X, H_Z   : np.uint8 arrays of shape (36, 72)
    A, B       : constituent 36×36 circulant matrices
    a_terms,
    b_terms    : polynomial term lists
    l, m       : group dimensions (both 6)
    """
    l, m = 6, 6
    a_terms = [(3, 0), (0, 1), (0, 2)]   # x^3 + y + y^2
    b_terms = [(0, 3), (1, 0), (2, 0)]   # y^3 + x + x^2

    A = _cyclic_matrix(a_terms, l, m)
    B = _cyclic_matrix(b_terms, l, m)

    H_X = np.hstack([A, B]).astype(np.uint8)
    H_Z = np.hstack([B.T, A.T]).astype(np.uint8)

    # Verify CSS condition: H_X H_Z^T = 0 mod 2
    assert np.all((H_X.astype(np.int32) @ H_Z.T.astype(np.int32)) % 2 == 0), \
        "CSS condition H_X H_Z^T ≠ 0 — check polynomial definitions."

    return H_X, H_Z, A, B, a_terms, b_terms, l, m


# ─── Tanner graph utilities ───────────────────────────────────────────────────

def get_tanner_graph(H: np.ndarray):
    """
    Extract edge list from parity-check matrix.

    Returns
    -------
    edges      : list of (check_idx, var_idx) tuples
    edge_array : np.int64 array of shape (n_edges, 2)
    """
    rows, cols = np.where(H == 1)
    edges = list(zip(rows.tolist(), cols.tolist()))
    return edges, np.stack([rows, cols], axis=1).astype(np.int64)


def get_orbit_labels(H_Z: np.ndarray,
                     a_terms: list, b_terms: list,
                     l: int, m: int) -> dict:
    """
    Assign a quasi-cyclic orbit id ∈ {0,…,5} to every edge in H_Z's
    Tanner graph.

    H_Z = [B^T | A^T]:
      v < l*m   (B^T block) → orbit = b_term index (0,1,2)
      v ≥ l*m   (A^T block) → orbit = 3 + a_term index (3,4,5)

    Returns
    -------
    orbit_labels : dict  (c, v) → orbit_id
    """
    lm = l * m
    orbit_labels = {}
    rows, cols = np.where(H_Z == 1)

    for c, v in zip(rows.tolist(), cols.tolist()):
        ci, cj = divmod(c, m)
        if v < lm:
            vi, vj = divmod(v, m)
            for idx, (di, dj) in enumerate(b_terms):
                if (vi + di) % l == ci and (vj + dj) % m == cj:
                    orbit_labels[(c, v)] = idx
                    break
        else:
            v2 = v - lm
            vi, vj = divmod(v2, m)
            for idx, (di, dj) in enumerate(a_terms):
                if (vi + di) % l == ci and (vj + dj) % m == cj:
                    orbit_labels[(c, v)] = 3 + idx
                    break

    missing = [(c, v) for c, v in zip(rows, cols) if (c, v) not in orbit_labels]
    assert not missing, f"Orbit labeling failed for edges: {missing[:5]}"

    return orbit_labels


# ─── Quick self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    H_X, H_Z, A, B, a_terms, b_terms, l, m = build_bb_72_12_6()
    print(f"H_X shape : {H_X.shape}  (expected 36×72)")
    print(f"H_Z shape : {H_Z.shape}  (expected 36×72)")
    print(f"Row weight H_X : {H_X.sum(axis=1).tolist()[:4]} …  (expected all 6)")
    print(f"Row weight H_Z : {H_Z.sum(axis=1).tolist()[:4]} …  (expected all 6)")

    edges, edge_arr = get_tanner_graph(H_Z)
    print(f"Tanner graph edges : {len(edges)}  (expected 36×6=216)")

    orbit_labels = get_orbit_labels(H_Z, a_terms, b_terms, l, m)
    from collections import Counter
    print(f"Orbit counts : {dict(sorted(Counter(orbit_labels.values()).items()))}")
    print("construct.py  ✓")
