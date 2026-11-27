"""Validate evidence files and derive report tables from the measured rows."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parents[1]
out = root/"verification"

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def timings(path):
    data = rows(path)
    keys = [(int(r["layers"]),int(r["variant"]),int(r["rank"]),int(r["simd"]),int(r["repeat"])) for r in data]
    expected = {(l,v,r,s,k) for l,(v,r),s,k in product((1,64),((2,1),(3,1),(3,4)),(0,1),range(3))}
    assert len(keys)==36 and set(keys)==expected
    cases = {}
    for key in sorted({k[:4] for k in keys}):
        group = [r for r,k in zip(data,keys) if k[:4]==key]
        lat = [float(r["us_per_layer_step"]) for r in group]
        assert all(0 < x < 1e6 for x in lat)
        assert all(int(r["main_bytes_per_layer"]) == 2**20 for r in group)
        cases["/".join(map(str,key))] = dict(mean=mean(lat),sd=stdev(lat),low=min(lat),high=max(lat),
            bytes=int(group[0]["logical_bytes_per_step"]),intensity=float(group[0]["estimated_flops_per_byte"]))
    return cases,data

if __name__=="__main__":
    archived,_ = timings(root/"results/latency.csv")
    audit,data = timings(out/"latency.csv")
    correctness = json.loads((out/"correctness.json").read_text())
    assert len(correctness)==18 and all(r["steps"]==1000 and r["rtol"]==0.0002 and r["atol"]==0.00002 for r in correctness)
    identical = correctness==json.loads((root/"results/mamba_correctness.json").read_text())
    phases=rows(out/"phases.csv")
    stage={}
    for rank in (1,4):
        group=[r for r in phases if int(r["rank"])==rank]
        assert len(group)==12
        stage[rank] = {p:mean(float(r["us_per_step"])/float(r["instrumented_total_us"])*100 for r in group if r["phase"]==p) for p in sorted({r["phase"] for r in group})}
    bandwidth=mean(float(r["best_MB_s"])*1e6 for r in rows(root/"results/hardware/stream_raw.csv") if r["threads"]=="1" and r["kernel"]=="Triad")
    summary=dict(reference_records_identical=identical,archived=archived,audit=audit,phase_percent=stage,stream_Bps=bandwidth,
        peak_MiB=max(int(r["peak_rss_bytes"]) for r in data)/2**20,
        max_array_MiB=max(int(r["allocated_array_bytes"]) for r in data)/2**20,
        all_ac=all(r.get("ac_before")=="True" and r.get("ac_after")=="True" for r in data),
        all_best_performance=all(r.get("overlay_before")==r.get("effective_overlay")=="ded574b5-45a0-4f42-8737-46345c09c238" for r in data),
        browser_ide_samples=sum(bool(r.get("browser_ide_at_start")) for r in data),
        overlays=sorted({r.get("effective_overlay","unrecorded") for r in data}),
        max_output=max(r["max_abs"]["output"] for r in correctness if r["variant"]==3))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

