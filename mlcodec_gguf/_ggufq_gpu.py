"""The mlcodec-gguf's law searches and code decode on an NVIDIA GPU (CuPy), the same bytes as the C library.

The CUDA source is NOT a port: gpu_source() takes the C functions of src_c/ggufq.c verbatim (the law searches, the code
predictor, the code and law packing) and compiles them with NVRTC and --fmad=false: every product and sum rounds on its
own as in the C build (-ffp-contract=off), the fused products the source writes (fmaf at the sites fz selects) stay fused,
and / and sqrt are IEEE. The AVX2 helpers are replaced by stubs that send each block down the scalar path, which gives the
same bits (tests/test_ggufq_x8.py). Checked against the C library in tests/test_ggufq_gpu.py; a restore is still checked
by sha256 at the end, so a GPU fault can only fail a restore, never pass a wrong one.

Used by gguf_repo.unpack(gpu=True); anything it does not cover (no CuPy or device, other types, codebook types, the
32-weight matrix search) goes to the C library as before."""
import threading
import numpy as np
from . import _ggufq as GQ
from ._gpu_source import gpu_source

LAW = ("Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q3_K")                        # law searches run here
DEC_ALL = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q3_K")   # code decode the GPU can do (tested)
# ... and where it is used: the K types. The 32-weight types decode at 0.5-3 GB/s on the CPU already, and their law needs
# no search, so sending their reference to the GPU only costs (measured, SmolLM2-360M, mostly Q5_0 / Q8_0: GPU slower)
DEC = ("Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q3_K")
CBX = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS")   # re-quantised whole here (requant)


class _Lazy:
    """sub-block scales left on the GPU: _lawfull asks for the few rows it needs"""
    def __init__(self, a): self.a = a
    def __getitem__(self, m):
        import cupy as cp
        return cp.asnumpy(self.a[cp.asarray(m)])


class DevRef:
    """a chunk's reference values on the GPU, (n, weights a block) float32. CPU code that needs them as numpy (a type the
    GPU does not cover, a re-derived law) gets them with np.asarray, computed from the file as before"""
    def __init__(self, dev, host_fn): self.dev, self._fn, self._h = dev, host_fn, None
    @property
    def shape(self): return self.dev.shape
    def host(self):
        if self._h is None: self._h = np.ascontiguousarray(self._fn(), np.float32)
        return self._h
    def __array__(self, dtype=None, copy=None):
        h = self.host(); return h if dtype is None else h.astype(dtype, copy=False)
    def __getitem__(self, k): return self.host()[k]


OPTIONS = ("--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")


def compile_module(src):
    """the CUDA source compiled with OPTIONS, through NVRTC itself: CuPy's RawModule appends -ftz=true after the caller's
    options (cupy/cuda/compiler.py), which flushes subnormal floats to zero where the C library keeps them (found on
    IQ3_S blocks whose weights are near 1e-22, 2026-12-20). Cached on disk by source, options, architecture and NVRTC
    version: the first run on a machine compiles (about a minute), later ones load."""
    import hashlib, os, cupy as cp
    from cupy.cuda import function
    from cupy_backends.cuda.libs import nvrtc
    cc = int(cp.cuda.Device().compute_capability); ok = [a for a in nvrtc.getSupportedArchs() if a <= cc]
    if not ok: raise RuntimeError("this NVRTC cannot compile for compute capability %d" % cc)
    cubin = max(ok) == cc; arch = ("-arch=sm_%d" if cubin else "-arch=compute_%d") % max(ok)   # newer GPU than NVRTC: PTX, the driver finishes it
    key = hashlib.sha256(("\0".join((src, arch) + OPTIONS) + repr(nvrtc.getVersion())).encode()).hexdigest()[:32]
    d = os.environ.get("MLCODEC_CUDA_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mlcodec")
    path = os.path.join(d, "ggufq_%s.%s" % (key, "cubin" if cubin else "ptx"))
    data = None
    if os.path.exists(path):
        with open(path, "rb") as f: data = f.read()
    if not data:
        prog = nvrtc.createProgram(src, "ggufq_gpu.cu", [], [])
        try:
            try: nvrtc.compileProgram(prog, list(OPTIONS) + [arch])
            except nvrtc.NVRTCError as e: raise RuntimeError("NVRTC: %s\n%s" % (e, nvrtc.getProgramLog(prog)[-3000:]))
            data = nvrtc.getCUBIN(prog) if cubin else nvrtc.getPTX(prog)
        finally: nvrtc.destroyProgram(prog)
        if isinstance(data, str): data = data.encode()
        try:
            os.makedirs(d, exist_ok=True); tmp = path + ".%d.tmp" % os.getpid()
            with open(tmp, "wb") as f: f.write(data)
            os.replace(tmp, path)
        except OSError: pass                                         # no cache: compiled again next time
    m = function.Module(); m.load(data)
    return m


class Gpu:
    TPB = 128

    def __init__(self):
        import cupy as cp
        self.cp = cp
        if cp.cuda.runtime.getDeviceCount() < 1: raise RuntimeError("no CUDA device")
        mod = compile_module(gpu_source())
        self.k_law, self.k_dec, self.k_deq, self.k_h2f, self.k_full, self.k_cxinit, self.k_requant = (mod.get_function(k) for k in
            ("k_law", "k_dec", "k_deq", "k_h2f", "k_full", "k_cxinit", "k_requant"))
        self.cx = {}; self.cx_lock = threading.Lock()               # codebook tables on the device, by type
        self.local = threading.local()
        self.name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()

    # each calling thread has its own CUDA stream (the restore's jobs overlap on the GPU) and its own pinned buffers
    def _st(self):
        L = self.local
        if getattr(L, "st", None) is None: L.st = self.cp.cuda.Stream(non_blocking=True); L.pin = {}
        return L.st

    def _pinned(self, slot, nbytes):
        L = self.local; m = L.pin.get(slot)
        if m is None or m[1] < nbytes:
            sz = max(nbytes, 1 << 20) * 5 // 4
            m = (self.cp.cuda.alloc_pinned_memory(sz), sz); L.pin[slot] = m
        return np.frombuffer(m[0], np.uint8, nbytes)

    def _up(self, a, slot):
        """numpy -> device through a pinned buffer, on the thread's stream"""
        a = np.ascontiguousarray(a); st = self._st()
        p = self._pinned(slot, a.nbytes).view(a.dtype).reshape(a.shape); np.copyto(p, a)
        d = self.cp.empty(a.shape, a.dtype); d.set(p, stream=st)
        return d

    def _down(self, d, out, slot):
        """device -> numpy out, through a pinned buffer; waits for the stream"""
        st = self._st(); p = self._pinned(slot, d.nbytes).view(d.dtype).reshape(d.shape)
        d.get(stream=st, out=p); st.synchronize(); np.copyto(out, p)
        return out

    def _grid(self, n): return ((n + self.TPB - 1) // self.TPB,), (self.TPB,)

    def dev_ref(self, mm, info, w0, w1, wpb, host_fn):
        """weights w0..w1 of a reference tensor (gguf_repo._ref_values) made on the GPU from the file's own bytes: float32
        as they are, f16 / bf16 bits converted there, a K-quant reference dequantised there. Anything else (column
        orders, scales, permuted rows, other types) is computed on the CPU by host_fn and copied up."""
        cp = self.cp; ty, off = info[1], info[3]; n = w1 - w0
        with self._st():
            if len(info) > 6 and any(x is not None for x in info[6:]): d = self._up(host_fn(), "ref").reshape(-1)
            elif ty == "F32": d = self._up(np.frombuffer(mm, np.float32, n, off + 4 * w0), "ref")
            elif ty in ("F16", "BF16"):
                h = self._up(np.frombuffer(mm, np.uint16, n, off + 2 * w0), "ref"); d = cp.empty(n, cp.float32)
                self.k_h2f(*self._grid(n), (h, np.int64(n), np.int32(ty == "BF16"), d))
            elif ty in DEC:
                bs, wr = GQ.info(ty)[:2]; b0, b1 = w0 // wr, -(-w1 // wr); nb = b1 - b0
                q = self._up(np.frombuffer(mm, np.uint8, nb * bs, off + b0 * bs), "ref"); y = cp.empty(nb * wr, cp.float32); err = cp.zeros(1, cp.int32)
                self.k_deq(*self._grid(nb), (np.int32(GQ.TID[ty]), q, np.int64(nb), y, err))
                d = y[w0 - b0 * wr:w1 - b0 * wr]
            else: d = self._up(host_fn(), "ref").reshape(-1)
            self._st().synchronize()
        return DevRef(cp.ascontiguousarray(d).reshape(-1, wpb), host_fn)

    def _ref(self, ref):
        """the device values of a chunk's reference: a DevRef's own, or a numpy array copied up (kept for the decode of
        the same chunk: same object)"""
        if isinstance(ref, DevRef): return ref.dev
        L = self.local
        if getattr(L, "src", None) is ref: return L.dev
        L.src = None; L.dev = None
        L.dev = self._up(np.ascontiguousarray(ref, np.float32), "ref32"); L.src = ref
        return L.dev

    def release(self):
        self.local.src = None; self.local.dev = None

    def _law(self, kind, ty, ref, qw, fz, want_sm):
        cp = self.cp; n = ref.shape[0]; nl = GQ.nlaw(ty)
        with self._st():
            out = cp.empty((n, nl), cp.uint16); sm = cp.empty((n, 32), cp.float32) if want_sm else None; err = cp.zeros(1, cp.int32)
            qd = self._up(np.ascontiguousarray(qw, np.float32), "qw") if qw is not None else None
            self.k_law(*self._grid(n), (np.int32(kind), np.int32(GQ.TID[ty]), self._ref(ref), qd if qd is not None else np.uint64(0),
                                        np.int64(n), np.uint64(fz), np.int32(nl), out, sm if sm is not None else np.uint64(0), err))
            law = self._down(out, np.empty((n, nl), np.uint16), "law")
            if int(err.get(stream=self._st())[0]): raise ValueError("no law for %s" % ty)
        return law, (_Lazy(sm) if sm is not None else None)

    # the same signatures as _ggufq's; a type not covered goes to the C library (a DevRef turns into numpy there)
    def lawpred(self, ty, ref, threads=None, keep=False, cheap=False):
        if ty not in LAW or not keep: return GQ.lawpred(ty, np.asarray(ref), threads, keep=keep, cheap=cheap)
        return self._law(1 if cheap else 0, ty, ref, None, 0, GQ.nhead(ty) < GQ.nlaw(ty))

    def lawpred_fz(self, ty, ref, threads=None, fz=0):
        if ty not in LAW: return GQ.lawpred_fz(ty, np.asarray(ref), threads, fz)
        return self._law(2, ty, ref, None, fz, GQ.nhead(ty) < GQ.nlaw(ty))

    def lawpred_w(self, ty, ref, qw=None, threads=None, fz=0):
        if ty not in LAW: return GQ.lawpred_w(ty, np.asarray(ref), qw, threads, fz)
        return self._law(3, ty, ref, qw, fz, True)

    def restore(self, kind, ty, blocks, ref, qw, fz, dl, z, cq=0):
        """a chunk of a predicted segment in one kernel (k_full): blocks (zeros, (n, block bytes)) get their law and codes.
        kind 0 search / 1 cheap / 2 fz / 3 importance-weighted; dl the stored law difference (n, nlaw) (& 0xFFFF);
        z the folded code residuals. = lawpred(keep) + _lawfull + lawput + decode on the CPU"""
        cp = self.cp; n = blocks.shape[0]; nl = GQ.nlaw(ty); z = np.ascontiguousarray(z); assert z.dtype in (np.uint8, np.uint16)
        dl = np.ascontiguousarray(dl, np.uint16); assert dl.shape == (n, nl) and ty in LAW
        with self._st():
            bd = cp.zeros(blocks.shape, cp.uint8); dd = self._up(dl, "dl"); zd = self._up(z, "z"); err = cp.zeros(1, cp.int32)
            qd = self._up(np.ascontiguousarray(qw, np.float32), "qw") if qw is not None else None
            self.k_full(*self._grid(n), (np.int32(kind), np.int32(GQ.TID[ty]), self._ref(ref), qd if qd is not None else np.uint64(0), np.int64(n),
                                         np.uint64(fz), np.int32(nl), np.int32(GQ.nhead(ty)), dd, bd, zd, np.int32(z.dtype == np.uint16), np.uint64(cq), err))
            self._down(bd, blocks, "blk")
            if int(err.get(stream=self._st())[0]): raise ValueError("container: a block the GPU could not rebuild (%s)" % ty)
        return blocks

    def _cx_ready(self, ty):
        """the quantiser tables of a codebook type copied here and hung into the device's CX (once a type)"""
        if ty in self.cx or ty in ("IQ4_NL", "IQ4_XS"): return
        with self.cx_lock:
            if ty in self.cx: return
            cp = self.cp; g, mp, nb, nq, qpos, nmax = GQ.cbx_tables(ty); d = [cp.asarray(a) for a in (g, mp, nb, nq, qpos)]
            self.k_cxinit((1,), (1,), (np.int32(GQ.TID[ty]), *d, np.int32(nmax)))
            cp.cuda.Device().synchronize(); self.cx[ty] = d

    def requant(self, ty, ref, qw=None, fz=0, gz=0, hint=None):
        """GQ.requant (hint None) or GQ.requant_h(..., hint=hint)[0] on the GPU: the block bytes ggml's quantiser writes
        for a codebook type, (n, block bytes) uint8. ref: numpy or a DevRef, (n, weights a block)."""
        cp = self.cp; bs, wpb = GQ.info(ty)[:2]; n = ref.shape[0]; self._cx_ready(ty)
        with self._st():
            out = cp.empty((n, bs), cp.uint8); err = cp.zeros(1, cp.int32)
            qd = self._up(np.ascontiguousarray(qw, np.float32), "qw") if qw is not None else None
            hd = self._up(np.ascontiguousarray(hint, np.int8), "hint") if hint is not None else None
            self.k_requant(*self._grid(n), (np.int32(GQ.TID[ty]), self._ref(ref), np.int64(n), qd if qd is not None else np.uint64(0), np.uint64(fz),
                                           np.uint64(gz), out, hd if hd is not None else np.uint64(0), np.int32(2 if hint is not None else 0), err))
            blk = self._down(out, np.empty((n, bs), np.uint8), "rq")
            if int(err.get(stream=self._st())[0]): raise ValueError("no exact re-quantisation for %s on the GPU" % ty)
        return blk

    def decode_z(self, ty, blocks, ref, z, threads=None, cq=0, force=False):
        """GQ.decode(ty, blocks, ref, GQ.unzig(z), cq=cq) with the folded residuals z: the codes are written into blocks.
        force: also the types the GPU can do but the CPU does faster (DEC_ALL; for tests)"""
        if ty not in (DEC_ALL if force else DEC): return GQ.decode(ty, blocks, np.asarray(ref), GQ.unzig(z, threads).reshape(blocks.shape[0], -1), threads, cq=cq)
        cp = self.cp; n = blocks.shape[0]; z = np.ascontiguousarray(z); assert z.dtype in (np.uint8, np.uint16)
        with self._st():
            bd = self._up(blocks, "blk"); zd = self._up(z, "z"); err = cp.zeros(1, cp.int32)
            self.k_dec(*self._grid(n), (np.int32(GQ.TID[ty]), bd, np.int64(n), self._ref(ref), zd, np.int32(z.dtype == np.uint16), np.uint64(cq), err))
            self._down(bd, blocks, "blk")
            if int(err.get(stream=self._st())[0]): raise ValueError("container: a quant code that no encoder writes")
        return blocks


_GPU = None


def get():
    """the GPU helper, or None where CuPy or a CUDA device is missing (then the C library does everything)"""
    global _GPU
    if _GPU is None:
        try: _GPU = Gpu()
        except Exception: _GPU = False
    return _GPU or None
