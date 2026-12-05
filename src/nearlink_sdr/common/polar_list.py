"""Bounded floating-point min-sum list decoder for the existing Polar code."""

from dataclasses import dataclass

import numpy as np

from nearlink_sdr.common.polar import PolarEncoder, get_polar_decoder

__all__ = ["PolarPath", "polar_list_paths"]


@dataclass(frozen=True)
class PolarPath:
    """One candidate in increasing max-log cost order."""

    bits: np.ndarray
    metric: float


def _visit(alpha, metrics, frozen, start, size):
    """Traverse the SC tree in order, returning beta, u, costs and parent indices."""
    paths, width = alpha.shape
    if width == 1:
        llr = alpha[:, 0]
        origins = np.arange(paths)
        if frozen[start]:
            bits = np.zeros((paths, 1), dtype=np.int8)
            return bits, bits, metrics + np.maximum(-llr, 0.), origins
        scores = metrics[:, None] + np.stack(
            (np.maximum(-llr, 0.), np.maximum(llr, 0.)), axis=1,
        )
        flat = scores.ravel()
        keep = np.argsort(flat, kind="stable")[:size]
        bits = (keep % 2).astype(np.int8)[:, None]
        return bits, bits, flat[keep], keep // 2

    half = width // 2
    a, b = alpha[:, :half], alpha[:, half:]
    left = np.minimum(abs(a), abs(b)) * np.sign(a) * np.sign(b)
    left_beta, left_bits, costs, parents = _visit(left, metrics, frozen, start, size)
    right = (1. - 2. * left_beta) * a[parents] + b[parents]
    right_beta, right_bits, costs, children = _visit(right, costs, frozen, start + half, size)
    beta = np.concatenate((left_beta[children] ^ right_beta, right_beta), axis=1)
    bits = np.concatenate((left_bits[children], right_bits), axis=1)
    return beta, bits, costs, parents[children]


def polar_list_paths(llr: np.ndarray, n: int, k: int, size: int) -> tuple[PolarPath, ...]:
    """Rank at most size candidates, for finite LLRs in the public ±64 scale."""
    if type(size) is not int or size not in (1, 2, 4, 8):
        raise ValueError("Need Polar list size 1, 2, 4 or 8")
    llr = np.asarray(llr, dtype=np.float64)
    if llr.shape != (n,) or not np.isfinite(llr).all() or np.any(np.abs(llr) > 64.):
        raise ValueError("Need one finite Polar codeword of LLRs within ±64")
    sc = get_polar_decoder(n, k)
    if size == 1:
        # Preserve the SSC rate-1 hard-decision tie rule, including quantized zeros.
        bits = sc.decode(llr)
        encoded = PolarEncoder(n, k).encode(bits)
        metric = np.maximum((2. * encoded - 1.) * llr, 0.).sum()
        return (PolarPath(bits, float(metric)),)
    frozen = np.ones(n, dtype=bool)
    frozen[sc.info_positions] = False
    _, u, costs, _ = _visit(llr[None, :], np.zeros(1), frozen, 0, size)
    rank = np.argsort(costs, kind="stable")
    return tuple(PolarPath(u[i, sc.info_positions], float(costs[i])) for i in rank)
