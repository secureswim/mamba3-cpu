"""Rebuild, validate, benchmark and plot the bonus from a single command."""
import argparse
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--cpu", type=int)
parser.add_argument("--ggml", action="store_true")
parser.add_argument("--audit", action="store_true", help="write an independent verification sweep under verification/")
args = parser.parse_args()
if args.audit and args.cpu is None:
    parser.error("--audit requires --cpu to pin measurements")
build = root/"build/cmake"
(root/"results").mkdir(exist_ok=True)

def run(*cmd):
    subprocess.run(cmd, cwd=root, check=True)

run("cmake","-S",".","-B",str(build),"-G","Ninja","-DCMAKE_BUILD_TYPE=Release",
    "-DBONUS_GGML="+("ON" if args.ggml else "OFF"))
run("cmake","--build",str(build),"--parallel","4")
out = root/("verification" if args.audit else "results")
out.mkdir(exist_ok=True)
run(sys.executable,"tests/check_mamba.py","--output", str(out/("correctness.json" if args.audit else "mamba_correctness.json")))
identity = subprocess.check_output([sys.executable,"tests/check_identity.py"],cwd=root,text=True)
print(identity, end="")
if args.audit:
    (out/"identity.txt").write_text(identity)
if args.ggml:
    executable = "mamba_ggml.exe" if sys.platform == "win32" else "mamba_ggml"
    output = subprocess.check_output([build/executable],cwd=root,text=True)
    (out/"ggml.txt").write_text(output)
cpu_args = [] if args.cpu is None else ["--cpu",str(args.cpu)]
if args.audit:
    run(sys.executable,"scripts/verify_bench.py",*cpu_args)
    run(sys.executable,"scripts/profile_phases.py",*cpu_args)
    run(sys.executable,"scripts/summarize_audit.py")
    run(sys.executable,"scripts/plot_audit.py")
else:
    run(sys.executable,"scripts/benchmark.py",*cpu_args)
    run(sys.executable,"scripts/plot.py")
