"""Diagnose additive DC on frozen synthetic IQ. Oracle modes are evidence only."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline

from nearlink_sdr.phy import stream_rx
from nearlink_sdr.phy.mac_interface import mac_result_from_events
from nearlink_sdr.phy.psk import rrc_filter
from nearlink_sdr.phy.psk_sync import PSKCaptureConfig
from nearlink_sdr.phy.strict_rx import PSKReceiveProfile
from nearlink_sdr.phy.tx_pipeline import TxConfig

FAMILIES = {"dc-only", "dc-iq", "iq-only", "clean"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def profile_for(spec):
    ft = spec["ft"]
    config = TxConfig(
        frame_type=ft, mcs_index=spec["mcs"], ctrl_bits_len=28 if ft == 2 else 27,
        pid=spec["pid"], whitening_seed=spec["scramble"], crc_len=spec["crc_width"],
        crc_seed=0x342157, head_llid=None if ft == 2 else 0x502A33,
        pilot_interval=spec["pilot"], symbol_rate_mhz=4,
        b1_code_block_mode="legacy" if ft == 2 else "standard",
    )
    return replace(PSKReceiveProfile.ordinary(config), allowed_mcs=(spec["mcs"],))


def read_capture(root, row):
    path = root / row["file"]
    assert sha(path.read_bytes()) == row["file_sha256"], path
    with np.load(path) as data:
        x, quiet = data["iq"], data["quiet"]
        truth = data["centers0"] if row["truth"] else np.empty(0)
    assert sha(x.tobytes()) == row["iq_sha256"], path
    assert sha(quiet.tobytes()) == row["quiet_sha256"], path
    return x, quiet, truth


def true_position_score(iq, profile, truth):
    """Score a fixed true sync for attribution after the receiver has run."""
    h = rrc_filter(.4, 4)
    delay = len(h) // 2
    y = np.convolve(iq, h, mode="full")[delay:delay+len(iq)]
    ref = profile.sync_symbols()
    centers = truth[:len(ref)]
    samples = CubicSpline(np.arange(len(y)), y)(centers)
    d = samples[1:]*samples[:-1].conj()
    expect = ref[1:]*ref[:-1].conj()
    return dict(score=float(abs(np.vdot(expect, d)) / max(
        float(np.linalg.norm(expect)*np.linalg.norm(d)), 1e-30)),
        difference_signal_energy=float(np.vdot(d, d).real),
        sync_energy=float(np.vdot(samples, samples).real))


def receiver(profile, iq, quiet, bypass):
    capture = PSKCaptureConfig(integer_screen=None) if bypass else PSKCaptureConfig()
    rx = stream_rx.PSKStreamReceiver(profile, quiet, capture_config=capture)
    rows = []
    search = stream_rx.search_psk_sync

    def observe(z, *args, **kwargs):
        diagnostics = kwargs["diagnostics"]
        result = search(z, *args, **kwargs)
        origin = rx._origin + len(rx._filtered) - len(z)
        rows.append(dict(first=origin, last=origin+len(z)-1,
                         lower=origin+kwargs["min_start"], **diagnostics))
        return result

    with patch.object(stream_rx, "search_psk_sync", observe):
        events = [*rx.feed(iq), *rx.finish()]
    return rx, events, rows


def run(manifest, output):
    root = manifest.parent
    output.mkdir(exist_ok=False, parents=True)
    result = []
    for row in json.loads(manifest.read_text()):
        spec = row["spec"]
        if spec["family"] not in FAMILIES:
            continue
        profile = profile_for(spec)
        iq, quiet, truth = read_capture(root, row)
        dc = spec["effects"].get("dc_factor", 0.)*spec["amplitude"]*.5*(1+.8j)
        cases = {"raw": (iq, False)}
        if dc:
            cases.update(bypass=(iq, True), oracle_dc=(iq-dc, False),
                         full_record_mean=(iq-np.mean(iq), False),
                         external_quiet_mean=(iq-np.mean(quiet), False))
        outcomes = {}
        for label, (x, bypass) in cases.items():
            rx, events, windows = receiver(profile, x, quiet, bypass)
            target = row["truth"][0]
            mac = [p.mac_payload.hex() for p in mac_result_from_events(events).packets]
            outcomes[label] = dict(
                exact=mac == [target["payload_hex"]], deliveries=len(mac),
                captured=any(abs(x["sync_start_raw"]-target["sync_raw"]) <= 4 for x in events),
                threshold=rx.threshold, capture_stats=rx.capture_stats,
                true_position=true_position_score(x, profile, truth), windows=windows,
                outcomes=[dict(status=x["frame"]["status"], start=x["sync_start_raw"],
                               score=x["sync_score"]) for x in events],
            )
        result.append(dict(
            id=spec["id"], family=spec["family"], iq_sha256=row["iq_sha256"],
            truth_sync=row["truth"][0]["sync_raw"], dc=[dc.real, dc.imag], cases=outcomes,
        ))
        print(spec["id"], {k: (v["captured"], v["exact"]) for k,v in outcomes.items()}, flush=True)
    assert len(result) == 48, "Need the frozen 12-by-four focused corpus"
    (output/"DIAGNOSIS.json").write_text(json.dumps(result, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.output)


if __name__ == "__main__":
    main()
