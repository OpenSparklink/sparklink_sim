"""Replay identical soft data from strict unknown-start IQ into bounded Polar lists."""

import argparse
import hashlib
import json
import resource
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts.model_coarse_ingress import shared
from tests.captured_frame_reference import packet
from tests.maximum_reference import channel

from nearlink_sdr.common.polar import _HAS_RUST_ACCEL
from nearlink_sdr.common.prbs import prbs9
from nearlink_sdr.phy import payload_list, rx_pipeline
from nearlink_sdr.phy.stream_rx import PSKStreamReceiver
from nearlink_sdr.phy.strict_rx import PSKReceiveProfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def capture(profile, iq, quiet, groups, *, sample_limit=None):
    calls = []
    original = rx_pipeline.decode_payload

    def observe(bits, cfg, length, *, llr=None, **options):
        result = original(bits, cfg, length, llr=llr, **options)
        calls.append((bits.copy(), cfg, length, None if llr is None else llr.copy(), result))
        return result

    rx = PSKStreamReceiver(profile, quiet)
    events = []
    with patch.object(rx_pipeline, "decode_payload", observe):
        if groups is None:
            events.extend(rx.feed(iq))
        else:
            rng = np.random.default_rng(groups)
            start = 0
            while start < len(iq):
                end = min(start + int(rng.integers(17, 921)), len(iq))
                events.extend(rx.feed(iq[start:end]))
                start = end
        events.extend(rx.finish())
    frames = [e for e in events if e["frame"]["status"] in
              ("valid", "bad_data_crc", "bad_code_block_crc")]
    assert len(frames) == len(calls), [(e["frame"]["status"]) for e in events]
    if sample_limit is not None:
        assert len(iq) == sample_limit
    calls_by_event = dict(zip((id(e) for e in frames), calls, strict=True))
    return events, calls_by_event


def _decode(call, size, aided):
    bits, cfg, length, llr, _ = call
    return rx_pipeline.decode_payload(bits, cfg, length, llr=llr, details=True,
                                      polar_list_size=size, polar_crc_aided=aided)


def compare(call, expected, sizes, *, truth_known):
    bits, cfg, _, llr, original = call
    names = [("SC", 1, False)]
    if llr is not None:
        for size in sizes:
            names.extend([(f"SCL{size}", size, False), (f"CA{size}", size, True)])
    llr_sha = None if llr is None else sha(llr.astype("<f8").tobytes())
    rows = {}
    for name, size, aided in names:
        ranked = []
        generate = payload_list.polar_payload_candidates

        def observe(*args):
            candidates = generate(*args)
            ranked.extend(candidates)
            return candidates

        start = time.perf_counter_ns()
        decoded = _decode(call, size, aided)
        elapsed = time.perf_counter_ns() - start
        tracemalloc.start()
        try:
            measured = _decode(call, size, aided)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if size > 1:
            with patch.object(payload_list, "polar_payload_candidates", observe):
                replay = _decode(call, size, aided)
            assert np.array_equal(replay.data_bits, decoded.data_bits)
        else:
            ranked = [decoded]
            assert (np.array_equal(decoded.data_bits, original.data_bits)
                    and decoded.passed == original.passed)
        assert np.array_equal(measured.data_bits, decoded.data_bits)
        errors = [int(np.count_nonzero(p.data_bits != expected)) for p in ranked]
        correct = np.flatnonzero(np.asarray(errors) == 0)
        bit_errors = int(np.count_nonzero(decoded.data_bits != expected))
        if not bit_errors and decoded.passed:
            pressure = "exact"
        elif not truth_known:
            pressure = "factory_wire_bits_unknown"
        elif not len(correct):
            pressure = "correct_payload_absent_from_list"
        elif bit_errors:
            pressure = "correct_payload_retained_unselected"
        else:
            pressure = "exact_payload_wrong_crc_or_block_bits"
        rows[name] = dict(
            CRC=decoded.data_crc, block_CRCs=decoded.code_block_crcs,
            accepted=decoded.passed, full=decoded.passed and bit_errors == 0,
            CRC_wrong=decoded.data_crc and bit_errors != 0,
            accepted_wrong=decoded.passed and bit_errors != 0, bit_errors=bit_errors,
            decoded_SHA256=sha(decoded.data_bits.tobytes()), classification=pressure,
            list_bit_errors=errors, list_passed=[p.passed for p in ranked],
            correct_ranks_one_based=[int(z) + 1 for z in correct] if truth_known else None,
            decoder_ns=elapsed, traced_peak_bytes=peak,
        )
    return dict(mcs=cfg.mcs_index, llr_SHA256=llr_sha, coded_bits_SHA256=sha(bits.tobytes()),
                decoders=rows)


def synthetic(spec):
    ft, mcs, size, pilot = (spec[k] for k in ("ft", "mcs", "size", "pilot"))
    cfg = shared.configuration(ft, mcs, pilot, size)
    cfg.pid = spec["seed"] % 6
    profile = replace(PSKReceiveProfile.ordinary(cfg), allowed_mcs=(mcs,))
    rng = np.random.default_rng(spec["seed"] + 7)
    data = rng.integers(0, 256, size, dtype=np.uint8)
    bits = np.unpackbits(data)
    symbols = packet(profile, data.tobytes())
    params = spec["params"]
    clean = spec["kind"] != "wide-noise"
    iq, quiet, after_40, step, _ = channel(
        symbols, **params, family="clean" if clean else "noise", snr_db=spec["snr"],
    )
    # Noise starts in the data field for the isolated decoder stress cases.
    preamble = {2: 40, 3: 48, 4: 64}[ft]
    sync = len(profile.sync_symbols())
    sync_at = after_40 + (preamble - 40) * step
    data_at = int(sync_at + (sync + {2: 34, 3: 160, 4: 320}[ft]) * step)
    region = iq[data_at : int(after_40 + (len(symbols) - 40) * step)]
    if spec["kind"] == "data-noise":
        power = float(np.mean(abs(region)**2))
        sigma = np.sqrt(power / (2. * 10**(spec["snr"]/10.)))
        region += sigma * (rng.normal(size=len(region)) + 1j*rng.normal(size=len(region)))
    elif spec["kind"] == "burst":
        first = len(region)//2
        region[first:first+7] += params["amplitude"] * (12-9j)
    elif spec["kind"] == "tone":
        iq += params["amplitude"] * .43 * np.exp(2j*np.pi*323000*np.arange(len(iq))/16e6)
    elif spec["kind"] == "wrong-sync":
        alternate = replace(profile, config=replace(cfg, pid=(cfg.pid + 1) % 6))
        other, *_ = channel(packet(alternate, data[::-1].tobytes()), **params, family="clean")
        iq += .50 * other
    return profile, iq, quiet, bits, sync_at


def plan(split):
    held = split == "holdout"
    pairs = ((2,6), (2,10), (3,6), (4,10), (2,8), (2,12))
    rows = []
    for i, (ft, mcs) in enumerate(pairs):
        for j in range(4 if mcs in (8,12) else 12):
            kind = (("clean","wide-noise","tone","data-noise","wide-noise","data-noise",
                     "data-noise","wrong-sync","data-noise","burst","data-noise","data-noise")
                    if held else
                    ("clean","tone","wide-noise","data-noise","data-noise","burst","data-noise",
                     "data-noise","data-noise","wrong-sync","data-noise","wide-noise"))[j]
            snr = ((5.8, 7.7, 6.5, 8.4, 6.1, 7.0) if held else
                   (6.2, 7.4, 5.4, 8.1, 6.7, 7.9))[(j + i) % 6] + (3 if mcs >= 10 else 0)
            size = ((21,66,37,129,83,47,255,112,9,72,26,173) if held else
                    (17,78,33,155,90,55,131,203,6,39,17,97))[(j + i) % 12]
            pilots = ((4,16,8) if held else (16,8,4))[(i+j)%3]
            seed = (102341 if held else 63137) + i*737 + j*27
            rows.append(dict(id=f"{split}-ft{ft}-mcs{mcs}-{j:02d}", ft=ft, mcs=mcs, size=size,
                             pilot=pilots, seed=seed, kind=kind, snr=snr,
                             params=dict(offset=((.712,.163,.525) if held else
                                                (.293,.654,.443))[(i+j)%3],
                                         ppm=((-100,25,85) if held else (-45,95,-70))[(i+j)%3],
                                         cfo=((-51000,63000,-27000) if held else
                                              (73000,-37000,79000))[(i+j)%3],
                                         prefix=33+17*j+11*i, seed=seed,
                                         amplitude=(.10,.16,.08,.21)[(j+2*i+held)%4])))
    return rows


def _trace(event):
    frame = event["frame"]
    return dict(status=frame["status"], start=event["sync_start_raw"],
                header=frame.get("header_crc"), length_ok=frame.get("length_ok"),
                length=frame.get("payload_length_bytes"), mcs=frame.get("mcs"))


def test_synthetic(spec, sizes, out):
    profile, iq, quiet, bits, sync = synthetic(spec)
    events, calls = capture(profile, iq, quiet, spec["seed"])
    associated = [e for e in events if abs(e["sync_start_raw"] - sync) <= 4]
    associated_ids = {id(e) for e in associated}
    scored = [compare(calls[id(e)], bits, sizes, truth_known=True) for e in associated
              if id(e) in calls and e["frame"]["mcs"] == spec["mcs"]
              and e["frame"]["payload_length_bytes"] == spec["size"]]
    assert len(scored) <= 1, spec
    for event in associated:
        if id(event) in calls:
            bits_rx, _, _, llr, _ = calls[id(event)]
            if llr is not None:
                np.savez_compressed(out / (spec["id"] + ".npz"), bits=bits_rx, llr=llr,
                                    centres=event["symbol_centers_raw"])
    unrelated = []
    for event in events:
        call = calls.get(id(event))
        if call is None or (id(event) in associated_ids and
                           event["frame"]["mcs"] == spec["mcs"] and call[2] == spec["size"]*8):
            continue
        modes = [("SC", 1, False)] + [(f"{name}{size}", size, aided)
                 for size in sizes for name, aided in (("SCL", False), ("CA", True))
                 if call[3] is not None]
        unrelated.append(dict(candidate=_trace(event),
                              delivered={name: _decode(call, size, aided).passed
                                         for name, size, aided in modes}))
    return dict(spec=spec, IQ_SHA256=sha(iq.tobytes()), quiet_SHA256=sha(quiet.tobytes()),
                payload_SHA256=sha(bits.tobytes()), expected_sync=sync,
                candidates=[_trace(e) for e in events],
                unrelated=unrelated,
                results=scored)


def checked_raw(root, row):
    raw = (root / row["path"]).read_bytes()
    assert len(raw) == row["bytes"] and sha(raw) == row["sha256"], row["sample_id"]
    x = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
    return x[:, 0].astype(float) + 1j*x[:, 1].astype(float)


def test_ws63(plan_path, sizes, out):
    frozen = json.loads(plan_path.read_text())
    root = Path(frozen["dataset"])
    profile = PSKReceiveProfile.ws63_ft2_a3(
        sync_word=int(frozen["sync_word"], 0), data_crc_seed=int(frozen["crc_seed"], 0),
        pilot_interval=0,
    )
    for row in frozen["records"]:
        data = checked_raw(root, row)
        family = row["sample_id"].rsplit("/", 1)[0]
        refs = [r for r in frozen["records"] if r["quiet"]
                and r["sample_id"].startswith(family+"/") and r != row]
        quiet = np.concatenate([checked_raw(root, r) for r in refs])
        events, calls = capture(profile, data, quiet, None, sample_limit=1048576)
        expected = prbs9(row["requested"]["length"] * 8)
        options = []
        for j, event in enumerate(events):
            if id(event) not in calls:
                continue
            call = calls[id(event)]
            correct_geometry = len(expected) == call[2] and call[1].mcs_index == row["expected_mcs"]
            if correct_geometry:
                result = compare(call, expected, sizes, truth_known=False)
                if call[3] is not None:
                    np.savez_compressed(out / (row["sample_id"].replace("/", "-")+f"-{j}.npz"),
                                        bits=call[0], llr=call[3],
                                        centres=event["symbol_centers_raw"])
            else:
                result = dict(rejected_for_scoring="unexpected length or MCS")
            options.append(dict(candidate=j, result=result))
        yield dict(input=row, candidates=[_trace(e) for e in events], results=options)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=("freeze", "development", "holdout", "ws63"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 4], choices=(2, 4, 8))
    args = parser.parse_args()
    out = args.output
    if args.mode == "freeze":
        out.mkdir(exist_ok=False)
        for split in ("development", "holdout"):
            (out / (split + ".json")).write_text(json.dumps(plan(split), indent=2) + "\n")
        return
    out.mkdir(exist_ok=False)
    if args.mode == "ws63":
        rows = test_ws63(args.plans, args.sizes, out)
    else:
        cases = json.loads((args.plans / (args.mode + ".json")).read_text())
        rows = (test_synthetic(spec, args.sizes, out) for spec in cases)
    with (out / "rows.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row, default=lambda x: x.item()) + "\n")
            f.flush()
    (out / "runtime.json").write_text(json.dumps(dict(
        rust_SC=_HAS_RUST_ACCEL, sizes=args.sizes,
        process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        list_times="untraced single calls; peak allocations measured in a separate call",
        numpy=np.__version__, source_SHA256=sha(Path(__file__).read_bytes()),
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
