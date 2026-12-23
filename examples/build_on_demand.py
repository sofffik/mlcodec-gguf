"""A server that keeps recipes and builds a quant when somebody asks for it.

    python build_on_demand.py            works in ./demo-server, asks itself for two files, then stops

One container a quant: a request then rebuilds only the file it needs. A finished file stays in the cache folder.
This shows the idea. It has no access control, no size limit for the cache and listens on this computer only.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md)."""
import hashlib
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from demo_model import make
from mlcodec_gguf import gguf_repo


class QuantStore:
    def __init__(self, folder, weights):
        self.folder, self.weights, self.lock = folder, weights, threading.Lock()
        self.cache = os.path.join(folder, "cache")
        os.makedirs(self.cache, exist_ok=True)

    def add(self, quant, imatrix=None):
        gguf_repo.pack([quant], os.path.join(self.folder, os.path.basename(quant) + ".fdlg"),
                       external=self.weights, imatrix=imatrix, log=lambda line: None)

    def names(self):
        return sorted(n[:-5] for n in os.listdir(self.folder) if n.endswith(".fdlg"))

    def path(self, name):
        """the quant file, built first if it is not in the cache. unpack() checks its SHA-256 or raises an error"""
        if name not in self.names(): raise KeyError(name)
        done = os.path.join(self.cache, name)
        with self.lock:                                            # two requests for one file build it once
            if not os.path.exists(done):
                with tempfile.TemporaryDirectory(dir=self.folder) as work:
                    built = gguf_repo.unpack(os.path.join(self.folder, name + ".fdlg"), work,
                                             external=self.weights, log=lambda line: None)
                    os.replace(built[0], done)                     # a half-built file is never visible
        return done


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try: path = store.path(self.path.lstrip("/"))
            except KeyError: return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.path.getsize(path)))
            self.end_headers()
            with open(path, "rb") as f: shutil.copyfileobj(f, self.wfile)

        def log_message(self, *args): pass
    return Handler


if __name__ == "__main__":
    shutil.rmtree("demo-server", ignore_errors=True)
    weights, quants, matrix = make("demo-server/demo")
    store = QuantStore("demo-server/store", [weights])
    want = {}
    for quant in quants:
        store.add(quant, matrix)
        want[os.path.basename(quant)] = hashlib.sha256(open(quant, "rb").read()).hexdigest()
        print("%-20s %8d bytes -> %6d bytes kept" % (os.path.basename(quant), os.path.getsize(quant),
                                                   os.path.getsize("demo-server/store/" + os.path.basename(quant) + ".fdlg")))
        os.remove(quant)                                           # the server keeps the recipes and the weights only

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(store))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ok = True
    for name in ("Tiny-Q6_K.gguf", "Tiny-Q6_K.gguf", "Tiny-IQ4_XS.gguf"):
        start = time.perf_counter()
        body = urllib.request.urlopen("http://127.0.0.1:%d/%s" % (server.server_port, name)).read()
        same = hashlib.sha256(body).hexdigest() == want[name]
        ok = ok and same
        print("GET /%-18s %6.0f ms  identical: %s" % (name, 1000 * (time.perf_counter() - start), same))
    server.shutdown()
    raise SystemExit(0 if ok else 1)
