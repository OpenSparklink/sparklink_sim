"""Independent path metric oracle and CRC boundaries for the optional list arm."""

from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from nearlink_sdr.common.code_block_seg import segment_without_crc
from nearlink_sdr.common.crc import crc_calculate
from nearlink_sdr.common.polar import PolarEncoder, get_polar_decoder
from nearlink_sdr.common.polar_list import PolarPath, polar_list_paths
from nearlink_sdr.phy.rx_pipeline import decode_payload
from nearlink_sdr.phy.tx_pipeline import TxConfig, encode_payload


def literal_sc(alpha, frozen, start=0):
    """Bitwise SC oracle for unquantized input without decoding ties."""
    n = len(alpha)
    if n == 1:
        bit = int(start not in frozen and alpha[0] < 0)
        return np.array([bit]), [bit]
    half = n // 2
    a, b = alpha[:half], alpha[half:]
    left, u_left = literal_sc(
        np.minimum(abs(a), abs(b)) * np.sign(a*b), frozen, start,
    )
    right, u_right = literal_sc(b + (1 - 2 * left)*a, frozen, start + half)
    return np.r_[left ^ right, right], u_left + u_right


@pytest.mark.parametrize("n,k", [(64, 45), (128, 90), (256, 51), (1024, 768)])
def test_list_one_reproduces_ssc_ties_and_soft_bits(n, k):
    rng = np.random.default_rng(n + k)
    sc = get_polar_decoder(n, k)
    soft = rng.normal(size=n)
    _, oracle = literal_sc(soft, sc.frozen_set)
    np.testing.assert_array_equal(sc.decode(soft), np.asarray(oracle)[sc.info_positions])
    for llr in (soft, rng.integers(-2, 3, n), np.zeros(n)):
        (path,) = polar_list_paths(llr, n, k, 1)
        assert np.array_equal(path.bits, get_polar_decoder(n, k).decode(llr))


def test_complete_list_matches_independent_exhaustive_channel_cost():
    n, k = 64, 3
    encoder = PolarEncoder(n, k)
    rng = np.random.default_rng(131)
    llr = rng.normal(size=n)
    words = [np.array(w, dtype=np.int8) for w in product((0, 1), repeat=k)]
    def cost(word):
        x = encoder.encode(word)
        return np.sum(abs(llr)[x != (llr < 0)])
    expected = sorted((cost(w), tuple(w)) for w in words)
    got = polar_list_paths(llr, n, k, 8)
    assert [tuple(p.bits) for p in got] == [w for _, w in expected]
    assert [p.metric for p in got] == pytest.approx([c for c, _ in expected])
    for size in (2, 4, 8):
        paths = polar_list_paths(np.zeros(n), n, k, size)
        assert len(paths) == len({tuple(p.bits) for p in paths}) == size
        assert not any(p.metric for p in paths)


@pytest.mark.parametrize("ft,length", [(2, 6), (3, 65), (4, 107)])
def test_decodes_complete_payload_and_truncation_starts_no_list(ft, length):
    cfg = TxConfig(frame_type=ft, mcs_index=6, whitening_seed=0x53,
                   crc_seed=0x123456, b1_code_block_mode="legacy" if ft == 2 else "standard")
    bits = np.random.default_rng(length).integers(0, 2, length*8, dtype=np.int8)
    coded = encode_payload(bits, cfg)
    llr = (1. - 2. * coded) * 5.
    checks = decode_payload(coded, cfg, len(bits), llr=llr, details=True,
                            polar_list_size=4, polar_crc_aided=True)
    assert len(checks.code_block_crcs) == (2 if ft == 4 else 0)
    assert checks.passed and np.array_equal(checks.data_bits, bits)
    with patch("nearlink_sdr.phy.payload_list.polar_list_paths", side_effect=AssertionError):
        bad = decode_payload(coded[:-1], cfg, len(bits), llr=llr[:-1], details=True,
                             polar_list_size=4, polar_crc_aided=True)
    assert not bad.passed and not bad.data_bits.size


def test_ft2_complete_frame_crc_can_select_a_nonleading_candidate():
    cfg = TxConfig(frame_type=2, mcs_index=6, whitening_seed=0x53, crc_seed=0x123456)
    bits = np.random.default_rng(4).integers(0, 2, 112, dtype=np.int8)
    crc = crc_calculate(bits, cfg.crc_poly, cfg.crc_len, seed=cfg.crc_seed)
    raw = np.r_[bits, crc]
    segments = segment_without_crc(raw, cfg.rate_str, crc_len=cfg.crc_len)
    assert len(segments) > 1
    words = []
    for i, (_, ref) in enumerate(segments):
        bad = ref.copy()
        bad[0] ^= 1
        words.append((PolarPath(bad, 0.), PolarPath(ref, 1.)) if i == 0
                     else (PolarPath(ref, 0.),))
    coded = encode_payload(bits, cfg)
    llr = (1. - 2.*coded) * 3.
    with patch("nearlink_sdr.phy.payload_list.polar_list_paths", side_effect=words):
        plain = decode_payload(coded, cfg, len(bits), llr=llr, details=True, polar_list_size=2)
    with patch("nearlink_sdr.phy.payload_list.polar_list_paths", side_effect=words):
        aided = decode_payload(coded, cfg, len(bits), llr=llr, details=True,
                               polar_list_size=2, polar_crc_aided=True)
    assert not plain.passed and not np.array_equal(plain.data_bits, bits)
    assert aided.passed and np.array_equal(aided.data_bits, bits)


def test_rejects_invalid_list_options_and_leaves_uncoded_path_on_original_bits():
    cfg = TxConfig(frame_type=2, mcs_index=8, whitening_seed=0x53)
    bits = np.zeros(48, dtype=np.int8)
    coded = encode_payload(bits, cfg)
    with patch("nearlink_sdr.phy.payload_list.polar_list_paths", side_effect=AssertionError):
        actual, passed = decode_payload(coded, cfg, len(bits), polar_list_size=4,
                                        polar_crc_aided=True)
    assert passed and np.array_equal(actual, bits)
    with pytest.raises(ValueError, match="list"):
        decode_payload(coded, cfg, len(bits), polar_list_size=True)
    with pytest.raises(ValueError, match="LLR"):
        decode_payload(coded, TxConfig(frame_type=2, mcs_index=6), len(bits), polar_list_size=2)
    with pytest.raises(ValueError, match="finite"):
        polar_list_paths(np.full(64, np.inf), 64, 10, 2)


def test_strict_receive_keeps_frontend_fixed_when_crc_selects_other_payload():
    from dataclasses import replace

    from scripts.compare_polar_lists import synthetic

    from nearlink_sdr.phy.mac_interface import mac_result_from_events
    from nearlink_sdr.phy.stream_rx import PSKStreamReceiver

    # One development trace where the true codeword remained on the ranked list.
    seed = 77777
    profile, iq, quiet, expected, _ = synthetic(dict(
        ft=2, mcs=10, size=93, pilot=8, seed=seed, kind="data-noise", snr=4.9,
        params=dict(offset=.443, ppm=-70, cfo=79000, prefix=214, seed=seed, amplitude=.125),
    ))
    decisions = []
    for size, aided in ((1, False), (2, False), (2, True)):
        rx = PSKStreamReceiver(replace(profile, polar_list_size=size, polar_crc_aided=aided),
                               quiet, timing_backend="python")
        events = [*rx.feed(iq[:977]), *rx.feed(iq[977:]), *rx.finish()]
        (event,) = events
        decisions.append(event)
        payloads = [p.mac_payload for p in mac_result_from_events(events).packets]
        assert payloads == ([np.packbits(expected).tobytes()] if size == 1 or aided else [])
        assert event["frame"]["header_crc"] is True
    assert [e["frame"]["status"] for e in decisions] == ["valid", "bad_data_crc", "valid"]
    for event in decisions[1:]:
        assert event["sync_start_raw"] == decisions[0]["sync_start_raw"]
        np.testing.assert_array_equal(
            decisions[0]["symbol_centers_raw"], event["symbol_centers_raw"],
        )
        assert event["frame"]["carrier"] == decisions[0]["frame"]["carrier"]
