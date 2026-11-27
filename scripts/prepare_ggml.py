"""Export the optional graph dependency from the tested llama.cpp revision."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REVISION = "8bb3cf0d216a5ae48360179f2931daf284be4d01"
BUILD = Path(__file__).resolve().parents[1] / "build" / "vendor"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-source", type=Path, help="existing llama.cpp Git checkout containing the pinned commit")
    args = parser.parse_args()
    target = BUILD / "ggml"
    if (target / ".revision").is_file() and (target / ".revision").read_text().strip() == REVISION:
        return
    if target.exists():
        parser.error(f"{target} already exists and has no matching revision marker")
    BUILD.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as scratch:
        work = Path(scratch)
        source = args.local_source
        if source is None:
            source = work / "llama.cpp"
            subprocess.run(["git", "init", "--quiet", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "fetch", "--depth=1",
                            "https://github.com/ggml-org/llama.cpp.git", REVISION], check=True)
        archive = work / "source.zip"
        subprocess.run(["git", "-C", str(source), "archive", "--format=zip", "-o",
                        str(archive), REVISION, "ggml", "LICENSE"], check=True)
        with ZipFile(archive) as files:
            files.extractall(work)
        tree = work / "ggml"
        shutil.copy2(work / "LICENSE", tree / "LICENSE")
        # Older MinGW headers lack these Windows thread-power definitions.
        cpu = tree / "src" / "ggml-cpu" / "ggml-cpu.c"
        code = cpu.read_text(encoding="utf-8")
        guard = "#if _WIN32_WINNT >= 0x0602\n        THREAD_POWER"
        if code.count(guard) != 1:
            raise RuntimeError("Unexpected Windows power guard in the pinned ggml source")
        cpu.write_text(code.replace(guard, "#if _WIN32_WINNT >= 0x0602 && "
                       "defined(THREAD_POWER_THROTTLING_CURRENT_VERSION) && "
                       "defined(THREAD_POWER_THROTTLING_EXECUTION_SPEED)\n        THREAD_POWER"), encoding="utf-8")
        (tree / ".revision").write_text(REVISION + "\n")
        tree.rename(target)
    print(f"Prepared ggml at {target}")


if __name__ == "__main__":
    main()
