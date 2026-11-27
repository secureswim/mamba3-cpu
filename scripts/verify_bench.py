"""Fresh processes give each repeat its own peak working set. Use after building."""
import argparse
import ctypes
import csv
import json
import random
import subprocess
import sys
import uuid
from pathlib import Path

import psutil
from benchmark import measure

root = Path(__file__).resolve().parents[1]


def overlay():
    guid = (ctypes.c_ubyte*16)()
    if ctypes.windll.powrprof.PowerGetEffectiveOverlayScheme(ctypes.byref(guid)) == 0:
        return str(uuid.UUID(bytes_le=bytes(guid)))
    return "unavailable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--case", nargs=5, type=int)
    args = parser.parse_args()
    if args.case:
        process = psutil.Process()
        process.cpu_affinity([args.cpu])
        free = psutil.virtual_memory().available
        battery = psutil.sensors_battery()
        initial_overlay = overlay() if sys.platform == "win32" else None
        apps = {"chrome.exe","msedge.exe","firefox.exe","code.exe","devenv.exe","pycharm64.exe"}
        running = sorted({p.info["name"] for p in psutil.process_iter(["name"])
                          if (p.info["name"] or "").lower() in apps})
        row = measure(*args.case)
        row["browser_ide_at_start"] = "|".join(running)
        row["free_before_bytes"] = free
        row["ac_before"] = battery.power_plugged if battery else None
        battery = psutil.sensors_battery()
        row["ac_after"] = battery.power_plugged if battery else None
        if sys.platform == "win32":
            row["peak_rss_bytes"] = process.memory_info().peak_wset
            row["overlay_before"] = initial_overlay
            row["effective_overlay"] = overlay()
        else:
            import resource
            row["peak_rss_bytes"] = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(row))
        return
    rows = []
    for repeat in range(3):
        cases = [(layers,version,rank,simd,repeat) for layers in (1,64)
                 for version,rank in ((2,1),(3,1),(3,4)) for simd in (0,1)]
        random.Random(225+repeat).shuffle(cases)
        for case in cases:
            command = [sys.executable,__file__,"--cpu",str(args.cpu),"--case",*map(str,case)]
            rows.append(json.loads(subprocess.check_output(command,text=True)))
    out = root/"verification"
    out.mkdir(exist_ok=True)
    with (out/"latency.tmp.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out/"latency.tmp.csv").replace(out/"latency.csv")


if __name__ == "__main__":
    main()
