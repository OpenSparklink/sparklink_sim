"""Frozen IQ comparison of bounded DC estimates on the strict software receiver."""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import lfilter
from scripts.diagnose_dc_capture import profile_for, read_capture, sha

from nearlink_sdr.phy import rx_pipeline
from nearlink_sdr.phy.dc_blocker import CausalDCBlocker, DCBlockerConfig
from nearlink_sdr.phy.dc_latch import StableDCBlocker
from nearlink_sdr.phy.mac_interface import mac_result_from_events
from nearlink_sdr.phy.stream_rx import PSKStreamReceiver

ARMS = ("raw", "quiet", "rolling64", "rolling128",
        "f5", "f6", "f7", "f8", "q5", "q6", "q7", "q8", "stable", "stable12")


def inputs_for(arm, x, quiet):
    """Offline array evaluation of causal sliding or pre-calibrated subtraction."""
    if arm == "quiet":
        bias = np.mean(quiet)
        return x-bias, quiet-bias
    if arm.startswith("rolling"):
        width = int(arm[7:])
        delayed = np.r_[np.zeros(width, complex), x][:-width]
        advanced = lfilter([1./width], [1.,-1.], x-delayed)
        return x-np.r_[0j, advanced[:-1]], quiet-np.mean(quiet)
    return x, quiet


def evaluate(arm, profile, x, q, record, block):
    x,q = inputs_for(arm,x,q)
    config = DCBlockerConfig(int(arm[1:]), arm.startswith("q")) if arm[0] in "fq" and (
        arm != "quiet") else None
    if arm in ("stable", "stable12"):
        config = DCBlockerConfig(fixed=arm=="stable12", mode="stable")
    rx = PSKStreamReceiver(profile,q,dc_blocker=config,quiet_batching=config is None)
    llrs = []
    original = rx_pipeline.decode_payload

    def observe(bits, cfg, bit_count, *, llr=None, **opts):
        result = original(bits, cfg, bit_count, llr=llr, **opts)
        llrs.append(None if llr is None else llr.copy())
        return result

    start = time.perf_counter_ns()
    with patch.object(rx_pipeline, "decode_payload", observe):
        events = [e for i in range(0,len(x),block) for e in rx.iter_feed(x[i:i+block])]
        events.extend(rx.finish())
    elapsed=(time.perf_counter_ns()-start)*1e-9
    truth = record["truth"]
    pairs = sorted((abs(r["sync_raw"]-e["sync_start_raw"]), i, j)
                   for i,e in enumerate(events) for j,r in enumerate(truth))
    used, association=set(),{}
    radius = 4.+max((t[0] for t in record["spec"]["effects"].get("taps",())), default=0.)
    for error,i,j in pairs:
        if error <= radius and i not in association and j not in used:
            association[i] = j
            used.add(j)
    rows=[]
    trace={}
    for i,e in enumerate(events):
        f=e["frame"]
        j=association.get(i)
        g=truth[j] if j is not None else None
        packets=mac_result_from_events([e]).packets
        good = bool(g is not None and g["expected_complete"] and
                    f.get("mcs")==g["mcs"] and f.get("payload_length_bytes")==g["bytes"]
                    and packets and packets[0].mac_payload.hex()==g["payload_hex"])
        rows.append(dict(id=i,truth=j,head=f.get("header_crc"),data=f.get("data_crc"),
                         length=f.get("payload_length_bytes"),mcs=f.get("mcs"),
                         status=f["status"],sync=float(e["sync_start_raw"]),
                         score=float(e["sync_score"]),valid=bool(packets),exact=good,
                         crc_false_delivery=bool(packets) and not good,
                         emitted=e["emitted_after_samples"]))
        trace[f"{i}-centers"]=e["symbol_centers_raw"]
    indices = (i for i,e in enumerate(events) if e["frame"]["status"] in
               ("valid", "bad_data_crc", "bad_code_block_crc"))
    for i, values in zip(indices,llrs,strict=True):
        if values is not None:
            trace[f"{i}-llr"] = values
    actual = None if rx.dc_blocker is None else dict(samples=rx.dc_blocker.samples,
                                                       clipped=rx.dc_blocker.clipped_components)
    if actual is not None:
        assert actual["samples"] == len(x)
        if isinstance(rx.dc_blocker, StableDCBlocker):
            actual.update(active_samples=rx.dc_blocker.active_samples,
                          activations=rx.dc_blocker.activations,releases=rx.dc_blocker.releases)
    return dict(rows=rows,stats=rx.capture_stats,duration=elapsed,backend=rx.timing_backend,
                filter=actual,memory=rx.peak_history_samples), trace


def numeric(x, shift):
    raw = np.rint(np.stack((x.real,x.imag))*2048)
    clip = int(np.count_nonzero((raw<-2048)|(raw>2047)))
    raw=np.clip(raw,-2048,2047)
    q=(raw[0]+1j*raw[1])/2048
    errors=[]
    for u,v in ((q,q),(q,x)):
        a=CausalDCBlocker(DCBlockerConfig(shift,True))
        b=CausalDCBlocker(DCBlockerConfig(shift))
        score=0.
        for i in range(0,len(x),4096):
            d=(a.advance(u[i:i+4096])-b.advance(v[i:i+4096]))*2048
            score=max(score,float(np.max(abs(d.real),initial=0.)),
                      float(np.max(abs(d.imag),initial=0.)))
        errors.append(score)
    return dict(clipped_components=clip, same_ADC_peak_codes=errors[0],
                analogue_peak_codes=errors[1], arithmetic_pass=errors[0]<=1.,
                analogue_pass=errors[1]<=2. if clip==0 else None)


def numeric_latch(x, quiet):
    raw = np.rint(np.stack((x.real,x.imag))*2048)
    clipping = int(np.count_nonzero((raw<-2048)|(raw>2047)))
    raw = np.clip(raw,-2048,2047)
    xq = (raw[0]+1j*raw[1])/2048
    power = float(np.mean(abs(quiet-np.mean(quiet))**2))
    results = []
    for source in (xq,x):
        exact = StableDCBlocker(DCBlockerConfig(fixed=True,mode="stable"),power)
        reference = StableDCBlocker(DCBlockerConfig(mode="stable"),power)
        bound = 0.
        for i in range(0,len(x),4096):
            df = (exact.advance(xq[i:i+4096])-reference.advance(source[i:i+4096]))*2048
            bound = max(bound,float(np.max(abs(df.real),initial=0.)),
                         float(np.max(abs(df.imag),initial=0.)))
        results.append(dict(peak_codes=bound, exact_activations=exact.activations,
                            float_activations=reference.activations,
                            exact_active_samples=exact.active_samples,
                            float_active_samples=reference.active_samples))
    return dict(clipped_components=clipping, same_ADC_peak_codes=results[0]["peak_codes"],
                analogue_peak_codes=results[1]["peak_codes"],
                arithmetic_pass=results[0]["peak_codes"]<=1.,
                analogue_pass=results[1]["peak_codes"]<=2. if clipping==0 else None,
                decisions=results)


def work(args):
    root,record,arms,cross,expected=args
    x,q,_=read_capture(root,record)
    p=profile_for(record["spec"])
    outputs,traces,num={}, {},{}
    if cross:
        assert len(cross)==2
    for arm in arms:
        actual,trace=evaluate(arm,p,x,q,record,191)
        assert actual["backend"]==expected
        if cross and arm in cross:
            paired={}
            for n in (len(x),503):
                b,t=evaluate(arm,p,x,q,record,n)
                shapes=(t.keys()==trace.keys() and all(t[k].shape==trace[k].shape for k in t))
                def difference(label):
                    return (max((float(np.max(abs(t[k]-trace[k]),initial=0.))
                                 for k in t if k.endswith(label)),default=0.) if shapes else None)
                paired[n]=dict(decisions=b["rows"]==actual["rows"],
                               peak_samples=difference("centers"), peak_llr=difference("llr"))
            actual["chunk"]=paired
        outputs[arm]=actual
        traces[arm]={k:sha(v.tobytes()) for k,v in trace.items()}
        if cross and arm.startswith("q") and arm!="quiet":
            num[arm]=numeric(x,int(arm[1:]))
        if cross and arm=="stable12":
            num[arm]=numeric_latch(x,q)
    return dict(id=record["spec"]["id"],input_sha256=record["iq_sha256"],
                file=record["file"],samples=len(x),family=record["spec"]["family"],
                truth=record["truth"],outputs=outputs,trajectories=traces,numeric=num)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--arms",nargs="+",required=True,choices=ARMS)
    parser.add_argument("--split")
    parser.add_argument("--family",nargs="+")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--backend",choices=("python","rust"),required=True)
    parser.add_argument("--details",nargs=2,choices=ARMS)
    args=parser.parse_args()
    rec=json.loads(args.manifest.read_text())
    items=[]
    for row in rec:
        s=row["spec"]
        if (args.split and s["split"]!=args.split) or (
            args.family and s["family"] not in args.family):
            continue
        subset = args.details if (s.get("index",0) in (0,4,8)
                                  and not s["negative_samples"] and args.details) else ()
        items.append((args.manifest.parent,row,tuple(args.arms),subset,args.backend))
    assert items
    context=multiprocessing.get_context("spawn")
    with args.output.open("x") as f, ProcessPoolExecutor(args.workers,mp_context=context) as pool:
        for i,row in enumerate(pool.map(work,items),1):
            f.write(json.dumps(row,default=lambda x:x.item(),allow_nan=False)+"\n")
            f.flush()
            if i%48==0 or i==len(items):
                print(args.output.name,i,len(items),flush=True)


if __name__=="__main__":
    main()
