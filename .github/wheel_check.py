"""Checks run against an installed mlcodec-gguf wheel, from a folder outside the checkout."""
import os
import sys


def check_import():
    import mlcodec_gguf
    path = mlcodec_gguf.__file__
    assert "site-packages" in path, "imported the checkout, not the installed package: " + path
    print("imported mlcodec_gguf", mlcodec_gguf.__version__, "from", path)
    return mlcodec_gguf


def check_native_files(pkg):
    libdir = os.path.join(os.path.dirname(os.path.abspath(pkg.__file__)), "_lib")
    files = sorted(os.listdir(libdir)); print("mlcodec_gguf/_lib:", ", ".join(files))
    name = {"win32": "ggufq.dll", "darwin": "libggufq.dylib"}.get(sys.platform, "libggufq.so")
    assert name in files and "ggufq_gpu.cu" in files, files


def check_gguf():
    import numpy as np
    from mlcodec_gguf import _ggufq as GQ
    GQ.lib()
    bs, wpb, nc = GQ.info("Q4_K")
    assert wpb == 256 and bs > 0 and nc > 0, "unexpected Q4_K info: %r" % ((bs, wpb, nc),)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 256)).astype(np.float32)
    blocks = np.zeros((1, bs), np.uint8)
    law = GQ.lawpred("Q4_K", x, 8)
    GQ.lawput("Q4_K", blocks, law)
    GQ.decode("Q4_K", blocks, x, np.zeros((1, nc), np.int16), 8)
    out = GQ.dequant("Q4_K", blocks)
    assert out.shape == (1, 256), "unexpected Q4_K dequant shape: %r" % (out.shape,)
    assert np.isfinite(out).all(), "Q4_K dequant gave non-finite values"
    print("ggufq loaded; tiny Q4_K lawpred/lawput/decode/dequant finite")


def check_gpu_source():
    from mlcodec_gguf._gpu_source import gpu_source
    src = gpu_source()
    assert "k_full" in src, "gpu_source() does not contain k_full"
    print("gpu_source() carries k_full (%d chars)" % len(src))


def main():
    check_native_files(check_import())
    check_gguf()
    check_gpu_source()
    print("wheel_check: OK")


if __name__ == "__main__":
    main()
