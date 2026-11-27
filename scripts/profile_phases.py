"""Measure time by phase in a separate, instrumented GCC build, one hot Mamba-3 layer."""
import argparse
import csv
import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import psutil
from mamba_cpu import ROOT, inputs, pointer_table

PHASES = ("copy_rotate_coefficients","channel_update_readout_gate","store_previous_key","store_previous_value")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", required=True, type=int)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    source = (ROOT/"src/mamba.cpp").read_text()
    start = source.index("    const int angles=n/4;")
    end = source.index("// Each layer owns", start)
    original = source[start:end]
    instrumented = original
    marks = [("        float *bk=", "auto tick=clock_type::now();"),
             ("        for(int j=0;j<p;++j)", "record(0,tick);"),
             ("        for(int r=0;r<rank;++r) std::memcpy(bprev", "record(1,tick);"),
             ("    }\n    std::memcpy(xprev", "record(2,tick);"),
             ("    std::memcpy(xprev", "auto tick=clock_type::now();"),
             ("    return 0;", "record(3,tick);")]
    for anchor, statement in marks:
        if instrumented.count(anchor) != 1:
            raise RuntimeError("Profiling anchor changed: "+anchor)
        instrumented = instrumented.replace(anchor, "        "+statement+"\n"+anchor)
    helpers = """using clock_type=std::chrono::steady_clock;
static double times[4]={};
static void record(int i, clock_type::time_point &last) {
    auto now=clock_type::now();
    times[i]+=std::chrono::duration<double>(now-last).count();
    last=now;
}
EXPORT double phase_seconds(int i) {return times[i];}
EXPORT void reset_times() {for(auto &v:times) v=0;}
"""
    source = source[:start]+instrumented+source[end:]
    source=source.replace("EXPORT int mamba_step(",helpers+"\nEXPORT int mamba_step(",1)
    build = ROOT/"build/phase-audit"
    build.mkdir(parents=True,exist_ok=True)
    path=build/"profile.cpp"
    path.write_text(source)
    binary=build/("phase.dll" if os.name=="nt" else "phase.so")
    subprocess.run(["g++","-O3","-std=c++17","-mavx2","-mfma","-shared","-fPIC",str(path),"-o",str(binary)],check=True)
    dll=ctypes.CDLL(str(binary))
    dll.mamba_ring.argtypes=[ctypes.c_int]*8+[ctypes.POINTER(ctypes.c_void_p)]
    dll.mamba_ring.restype=ctypes.c_double
    dll.phase_seconds.argtypes=[ctypes.c_int]
    dll.phase_seconds.restype=ctypes.c_double
    out=ROOT/"verification"
    out.mkdir(exist_ok=True)
    with (out/"phases.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["rank","repeat","phase","us_per_step","instrumented_total_us"])
        for repeat in range(3):
            for rank in (1,4):
                values=inputs(16,128,128,rank)
                table=pointer_table([values])
                dll.mamba_ring(10,1,16,128,128,rank,3,1,table)
                dll.reset_times()
                rounds=600
                total=dll.mamba_ring(rounds,1,16,128,128,rank,3,1,table)
                for i,name in enumerate(PHASES):
                    writer.writerow([rank,repeat,name,dll.phase_seconds(i)*1e6/rounds,total*1e6])


if __name__=="__main__":
    main()

