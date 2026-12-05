"""Build the DFlash2 text and image engine on Apple Silicon after applying splash.patch and nvfp4.patch."""
from pathlib import Path
import subprocess
import os

root = Path(__file__).resolve().parent
repo = root / "splash-subset"
runtime = repo / "runtime"
build = repo / "build"
profile = root / "decode-profile"
mapped = profile / "strata-mapped"
mixed = root / "mixed-prefill"
compiler = ["xcrun", "-sdk", "macosx", "clang++"]
flags = ["-std=c++20", "-O3", "-mmacosx-version-min=26.4", "-DSPLASH_QWEN4_DRAFT"]
includes = ["-I" + str(p) for p in (mapped, runtime, runtime / "model")]
def run(*command):
    subprocess.run(command, check=True, cwd=repo)
run("make", "-j" + os.getenv("JOBS", "2"), "CXX=xcrun -sdk macosx clang++ -DSPLASH_QWEN4_DRAFT",
    "build/engine/libsplash.a", "build/engine/BuildIdentity.hpp")
main = build / "qwen4-main.o"
run(*compiler, *flags, *includes, "-fobjc-arc", "-include", build / "engine/BuildIdentity.hpp",
    "-c", profile / "qsa-serve-main.mm", "-o", main)
for name in ("MoE", "KernelSelection"):
    run(*compiler, *flags, "-I" + str(runtime), "-c", mixed / (name + ".cpp"), "-o", mixed / (name + ".o"))
run(*compiler, *flags, *includes, main, profile / "serve-qsa-runtime.cpp", mapped / "DFlashDraft.cpp",
    mapped / "Selector.cpp", profile / "draft-q8.cpp", profile / "serve-qsa.cpp",
    mixed / "MoE.o", mixed / "KernelSelection.o", build / "engine/libsplash.a",
    "-framework", "Metal", "-framework", "Foundation", "-framework", "IOKit", "-framework", "IOSurface",
    "-o", build / "splash-strata-served-qsa")
