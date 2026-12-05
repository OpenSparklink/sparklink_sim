"""Unknown-start IQ through the scheduled capture owner and strict software MAC."""

from dataclasses import replace

import numpy as np
import pytest

from tests.captured_frame_reference import delivered, fixture, receive


@pytest.mark.parametrize(
    ("ft", "mcs", "size", "pilot", "block_crcs"),
    [(2, 6, 65, 8, ()), (2, 10, 65, 8, ()), (3, 6, 91, 8, ()),
     (4, 10, 107, 4, (True, True))],
)
def test_owned_coded_iq_reaches_mac(ft, mcs, size, pilot, block_crcs):
    profile, iq, quiet, payload, _, _ = fixture(ft, mcs=mcs, size=size, pilots=pilot)
    if ft != 2:
        # B1 supplies the actual MCS after the CRC24B, independent of prior MCS8.
        profile = replace(profile, config=replace(profile.config, mcs_index=8),
                          allowed_mcs=(8, mcs))
    checks = []
    _, frames, reads, owner, source, _ = receive(
        profile, iq, quiet, groups=(101, 7, 31), retire_before_fine=True,
        decoder_observer=checks.append,
    )
    assert delivered(frames) == [payload] and source.done
    assert len(checks) == owner.stats["header_valid"] == 1
    row = next(event["frame"] for event, mac in frames if mac.packets)
    assert row["header_crc"] is row["data_crc"] is row["length_ok"] is True
    assert row["mcs"] == mcs and row["payload_length_bytes"] == size
    assert row.get("code_block_crcs") == (block_crcs or None)
    assert row["soft_information"]["method"] == "maxlog"
    indices = [word["index"] for word in reads]
    assert indices == list(range(indices[0], indices[0] + len(indices)))


def test_coded_capture_preserves_starvation_eof_and_silence_without_delivery():
    profile, iq, quiet, _, nsym, step = fixture(2, mcs=6, size=65, pilots=8)
    prefix = iq[:int(550 + (nsym - 40) * step)]
    _, frames, _, _, _, _ = receive(profile, prefix, quiet, retire_before_fine=True)
    assert not delivered(frames)
    (row,) = [e["frame"] for e, _ in frames]
    assert row["status"] == "truncated_data" and row["header_crc"] is True
    assert row["data_crc"] is None

    _, frames, reads, _, _, _ = receive(profile, np.zeros(4096, complex), quiet)
    assert not frames and not reads

    profile, iq, quiet, _, _, _ = fixture(2, mcs=6, size=203, pilots=8)
    checks = []
    _, frames, reads, _, _, outcomes = receive(
        profile, iq, quiet, defect=3200, decoder_observer=checks.append,
        retire_before_fine=True,
    )
    assert any(e["status"] == "source_epoch_aborted" for e in outcomes)
    assert not delivered(frames) and not checks and all(r["index"] < 3200 for r in reads)
