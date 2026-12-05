"""Causal stable bias qualification, release and finite service assumptions."""
import numpy as np
import pytest

from nearlink_sdr.phy.dc_blocker import DCBlockerConfig
from nearlink_sdr.phy.dc_latch import StableDCBlocker
from nearlink_sdr.phy.mac_interface import mac_result_from_events
from nearlink_sdr.phy.stream_rx import PSKStreamReceiver
from nearlink_sdr.sim.dc_word_flow import DCWordFlow
from tests.captured_frame_reference import fixture


@pytest.mark.parametrize("fixed",[False,True])
def test_two_completed_windows_latch_and_two_low_energy_windows_release(fixed):
    bias = (265-489j)/2048
    model = StableDCBlocker(DCBlockerConfig(fixed=fixed,mode="stable"),1e-5)
    original = np.full(128,bias)
    np.testing.assert_array_equal(model.advance(original),original)
    assert model.activations == 1
    np.testing.assert_array_equal(model.advance(np.full(256,bias)),np.zeros(256))
    assert model.active_samples == 256
    # Block-low energy decides at each boundary. The release takes
    # effect on the immediately following edge.
    np.testing.assert_array_equal(model.advance(np.zeros(128)),np.full(128,-bias))
    np.testing.assert_array_equal(model.advance(np.zeros(1)),np.zeros(1))
    assert model.releases == 1


@pytest.mark.parametrize("fixed",[False,True])
def test_disagreeing_dc_blocks_and_in_band_tone_do_not_latch(fixed):
    x = np.r_[np.full(64,.125+.25j),np.full(64,-.25-.125j),
              .35*np.exp(2j*np.pi*np.arange(256)*.031)]
    model = StableDCBlocker(DCBlockerConfig(fixed=fixed,mode="stable"),1e-6)
    assert len(model.advance(x)) == len(x)
    assert model.activations == model.active_samples == 0


@pytest.mark.parametrize("fixed",[False,True])
def test_strict_psk_through_latch_arbitrary_chunks(fixed):
    profile,iq,quiet,expected,_,_ = fixture(2,mcs=6,size=65,pilots=8)
    iq = iq*.01 + .067-.049j
    behavior=[]
    for step in (1,107,len(iq)):
        rx = PSKStreamReceiver(profile,quiet*.01,quiet_batching=False,
                               dc_blocker=DCBlockerConfig(fixed=fixed,mode="stable"))
        events = [e for n in range(0,len(iq),step) for e in rx.feed(iq[n:n+step])]
        events.extend(rx.finish())
        assert rx.dc_blocker.samples == len(iq) and rx.dc_blocker.activations == 1
        assert [p.mac_payload for p in mac_result_from_events(events).packets] == [expected]
        behavior.append(events[0]["symbol_centers_raw"])
    for actual in behavior[1:]:
        np.testing.assert_array_equal(actual,behavior[0])


@pytest.mark.parametrize("clock", [100,160,200])
def test_stable_calendar_charges_long_window_edge_with_finite_credit(clock):
    flow = DCWordFlow(clock*10**6, stable=True)
    actual = flow.simulate(4096)
    assert actual["arrivals"] == actual["consumed"] == 4096 and actual["dropped"] == 0
    assert actual["max_edges"] >= 12
    assert flow.estimate()["square_lanes_reused"] == 2
    overloaded = flow.simulate(4096,stalls=((957,1319),))
    assert overloaded["dropped"] > 0 and overloaded["peak_output"] <= flow.depth
