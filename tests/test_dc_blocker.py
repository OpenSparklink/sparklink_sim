"""Finite DC arithmetic and actual PSK stream integration."""

import numpy as np
import pytest

from nearlink_sdr.phy.dc_blocker import CausalDCBlocker, DCBlockerConfig
from nearlink_sdr.phy.mac_interface import mac_result_from_events
from nearlink_sdr.phy.stream_rx import PSKStreamReceiver
from nearlink_sdr.sim.dc_word_flow import DCWordFlow
from tests.captured_frame_reference import fixture


@pytest.mark.parametrize("shift", [5, 6, 7, 8])
def test_shift_feedback_error_bounded_on_full_scale_alternating_and_random_input(shift):
    rng = np.random.default_rng(6253)
    codes = rng.integers(-2048, 2048, size=(2, 2000))
    codes[:, :420] = -2048
    codes[:, 420:933] = 2047
    x = (codes[0]+1j*codes[1])/2048
    floating = CausalDCBlocker(DCBlockerConfig(shift))
    fixed = CausalDCBlocker(DCBlockerConfig(shift, True))
    actual = fixed.advance(x)
    error = (actual-floating.advance(x))*2048
    assert max(np.max(abs(error.real)), np.max(abs(error.imag))) <= 1.
    assert np.max(abs(actual.real)) < 2.
    assert fixed.clipped_components == 0
    for state in (fixed.state_i, fixed.state_q):
        assert -(2048 << shift) <= state <= (2047 << shift)


def test_fixed_adc_saturation_and_strict_inputs():
    model = CausalDCBlocker(DCBlockerConfig(7, True))
    a = model.advance(np.array([2-2j]))
    assert a[0] == 2047/2048-1j
    assert model.clipped_components == 2 and model.samples == 1
    for invalid in (np.zeros((3, 1)), [np.inf], np.zeros(4097), [complex(np.nan, 0)]):
        with pytest.raises(ValueError):
            model.advance(invalid)
    assert model.samples == 1
    with pytest.raises(ValueError):
        DCBlockerConfig(True)
    with pytest.raises(ValueError):
        DCBlockerConfig(7, 1)


@pytest.mark.parametrize("fixed", [False, True])
def test_dc_is_causal_and_chunking_does_not_affect_output(fixed):
    x = np.r_[np.full(731, .31-.14j), np.full(41, -.19+.02j)]
    a = CausalDCBlocker(DCBlockerConfig(7, fixed))
    b = CausalDCBlocker(DCBlockerConfig(7, fixed))
    y = a.advance(x)
    actual = np.concatenate([b.advance(x[:2]), b.advance(x[2:631]), b.advance(x[631:])])
    np.testing.assert_array_equal(y, actual)
    np.testing.assert_array_equal(y[:731], CausalDCBlocker(DCBlockerConfig(7, fixed))
                                  .advance(x[:731]))
    assert abs(y[730]) < .002


@pytest.mark.parametrize("fixed", [False, True])
def test_dc_recovers_stream_and_never_counts_eof_zeros_as_adc_input(fixed):
    profile, iq, quiet, expected, _, _ = fixture(2, size=65, mcs=6, pilots=8)
    iq = iq*.01+.067-.049j
    quiet = quiet*.01
    raw = PSKStreamReceiver(profile, quiet)
    assert not mac_result_from_events([*raw.feed(iq), *raw.finish()]).packets
    previous = None
    for size in (len(iq), 113):
        rx = PSKStreamReceiver(profile, quiet, dc_blocker=DCBlockerConfig(7, fixed),
                               quiet_batching=False)
        events = [event for i in range(0, len(iq), size)
                  for event in rx.feed(iq[i:i+size])]
        events.extend(rx.finish())
        assert [p.mac_payload for p in mac_result_from_events(events).packets] == [expected]
        assert rx.dc_blocker.samples == len(iq)
        current = events[0]["symbol_centers_raw"]
        if previous is not None:
            np.testing.assert_array_equal(current, previous)
        previous = current
    with pytest.raises(ValueError, match="quiet_batching"):
        PSKStreamReceiver(profile, quiet, dc_blocker=DCBlockerConfig())


def test_calendar_has_bounded_overload_and_counts_lost_tags_without_backpressure():
    flow = DCWordFlow(100_000_000)
    observed, dropped = [], []
    stats = flow.simulate(2000, sink=lambda tag, edge: observed.append(tag))
    assert observed == list(range(2000))
    assert stats["max_edges"] == 4 and stats["dropped"] == 0
    observed.clear()
    result = flow.simulate(1000, stalls=((200, 500),),
                           sink=lambda tag, edge: observed.append(tag),
                           drop_sink=lambda tag, edge: dropped.append(tag))
    assert sorted(observed+dropped) == list(range(1000))
    assert result["dropped"] == len(dropped) > 0
    assert max(result["peak_input"], result["peak_output"]) <= flow.depth
    assert not result["adc_backpressure"]
    assert flow.estimate()["ii_cycles"] == 3
