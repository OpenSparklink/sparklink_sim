"""Bounded payload lists. Only complete CRC coverage can guide a decision."""

from itertools import product

import numpy as np

from nearlink_sdr.common.crc import CRC24B_POLY, crc_check
from nearlink_sdr.common.polar_list import PolarPath, polar_list_paths
from nearlink_sdr.phy.rx_pipeline import PayloadChecks

__all__ = ["polar_payload_candidates"]


def _merge(left, right, size):
    """Keep only the best size combinations of the two bounded input lists."""
    pairs = sorted(product(left, right), key=lambda pair: pair[0].metric + pair[1].metric)
    return tuple(PolarPath(np.concatenate((a.bits, b.bits)), a.metric + b.metric)
                 for a, b in pairs[:size])


def _candidates(words, size):
    paths = (PolarPath(np.empty(0, dtype=np.int8), 0.),)
    for llr, n, k in words:
        paths = _merge(paths, polar_list_paths(llr, n, k, size), size)
    return paths


def polar_payload_candidates(words, plan, cfg, size, crc_aided):
    """Build ranked complete frame candidates from consecutive descrambled words.

    No lookup of expected bytes. FT2 has only the frame CRC. With B1, subwords
    are assembled before CRC24B is evaluated at each complete logical block.
    """
    if not plan:
        return tuple(PayloadChecks(p.bits[:-cfg.crc_len], bool(crc_check(
            p.bits, cfg.crc_poly, cfg.crc_len, seed=cfg.crc_seed)), ())
                     for p in _candidates(words, size))

    # At most size paths, ordered by summed max-log path metric. CRC state is
    # retained with each path when a B1 logical block has been checked.
    frames = [(0., np.empty(0, dtype=np.int8), ())]
    seed = cfg.crc_seed if cfg.b1_code_block_mode == "standard" else 0
    for block in plan:
        raw = _candidates((next(words) for _ in block.codewords), size)
        block_options = []
        for path in raw:
            bits = path.bits[-(block.data_bits + block.crc_bits):]
            check = () if not block.crc_bits else (
                bool(crc_check(bits, CRC24B_POLY, block.crc_bits, seed=seed)),
            )
            block_options.append((path.metric, bits[:block.data_bits], check))
        if crc_aided and any(all(check) for _, _, check in block_options):
            block_options = [candidate for candidate in block_options if all(candidate[2])]
        best = sorted(product(frames, block_options), key=lambda pair: pair[0][0] + pair[1][0])
        frames = [(a[0] + b[0], np.concatenate((a[1], b[1])), a[2] + b[2])
                  for a, b in best[:size]]
    return tuple(PayloadChecks(bits[:-cfg.crc_len], bool(crc_check(
        bits, cfg.crc_poly, cfg.crc_len, seed=cfg.crc_seed)), checks)
                 for _, bits, checks in frames)
