"""mlcodec-gguf: quantised GGUF files as small recipes, rebuilt byte for byte.

    import mlcodec_gguf as mg
    mg.pack(["model-Q4_K_M.gguf", "model-Q6_K.gguf"], "quants.fdlg", external=["model.safetensors"], imatrix="imatrix.dat")
    mg.unpack("quants.fdlg", "restored", external=["model.safetensors"])
    report = mg.verify("model-Q4_K_M.gguf", ["model.safetensors"], imatrix="imatrix.dat")      # report["verdict"]: exact, differs, incomplete

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; commercial use needs a written licence (LICENSE.md, COMMERCIAL.md).
"""
__version__ = "0.1.0"
from .gguf_repo import pack, rank_external, unpack
from .gguf_verify import verify
from .gguf_hub import pull, recipe

__all__ = ["pack", "unpack", "rank_external", "verify", "recipe", "pull", "__version__"]
