#!/usr/bin/env python3
"""Assembles the parts of a CUDA toolkit that clang needs to compile CUDA (headers,
libdevice, ptxas, libcudart) from NVIDIA's pip wheels, without nvcc or a GPU:

    python3 scripts/cuda_for_clang.py <dir>
    C2_CUDA_PATH=<dir> cargo test --test gpu

Linking a finished program also needs `fatbinary` from the full toolkit."""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

WHEELS = [
    "nvidia-cuda-nvcc-cu12==12.9.86",
    "nvidia-cuda-runtime-cu12==12.9.79",
    "nvidia-cuda-cccl-cu12==12.9.27",
    "nvidia-curand-cu12==10.3.10.19",
]
KEEP = ("/include/", "/bin/ptxas", "/nvvm/libdevice/", "cuda_runtime/lib/")


def main(out: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q", "-d", tmp, *WHEELS], check=True)
        x = pathlib.Path(tmp, "x")
        for wheel in pathlib.Path(tmp).glob("*.whl"):
            with zipfile.ZipFile(wheel) as z:
                z.extractall(x, [n for n in z.namelist() if any(k in n for k in KEEP)])
        nv = x / "nvidia"
        for d in ("include", "bin", "lib64", "nvvm"):
            (out / d).mkdir(parents=True, exist_ok=True)
        for inc in nv.glob("*/include"):
            shutil.copytree(inc, out / "include", dirs_exist_ok=True)
        shutil.copy(nv / "cuda_nvcc/bin/ptxas", out / "bin/ptxas")
        (out / "bin/ptxas").chmod(0o755)
        shutil.copytree(nv / "cuda_nvcc/nvvm/libdevice", out / "nvvm/libdevice", dirs_exist_ok=True)
        for lib in (nv / "cuda_runtime/lib").iterdir():
            shutil.copy(lib, out / "lib64" / lib.name)
        link = out / "lib64/libcudart.so"
        if not link.exists():
            link.symlink_to("libcudart.so.12")
        (out / "version.txt").write_text("CUDA Version 12.9.0\n")
    print(f"CUDA for clang in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: scripts/cuda_for_clang.py <dir>")
    main(pathlib.Path(sys.argv[1]).resolve())
