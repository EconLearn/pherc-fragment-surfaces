"""Minimal reader for Forrest's volcomp zarr v3 stores (sharding_indexed 1024^3, inner 128^3 volcomp chunks).
HTTP range reads; decode via volcomp_shim (vendored SuperOptimizer/volume-compressor @81f65196, MIT)."""
import os, json, ctypes, struct, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
_LIB = ctypes.CDLL(os.environ.get('VOLCOMP_LIB', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libvolcomp.so')))
_LIB.volcomp_shim_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
C = 128
def _get(url, rng=None, tries=10):
    import time as _t
    for t in range(tries):
        try:
            rq = urllib.request.Request(url, headers={'Range': 'bytes=%d-%d' % rng} if rng else {})
            with urllib.request.urlopen(rq, timeout=120) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if t == tries - 1: raise RuntimeError('HTTP %d %s' % (e.code, url))
        except Exception as e:
            if t == tries - 1: raise RuntimeError('GET failed %s: %s' % (url, e))
        _t.sleep(min(60, 2 * 2 ** t))
def _get_suffix(url, n, tries=10):
    import time as _t
    for t in range(tries):
        rq = urllib.request.Request(url, headers={'Range': 'bytes=-%d' % n})
        try:
            with urllib.request.urlopen(rq, timeout=120) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if t == tries - 1: raise RuntimeError('HTTP %d %s' % (e.code, url))
        except Exception as e:
            if t == tries - 1: raise RuntimeError('GET failed %s: %s' % (url, e))
        _t.sleep(min(60, 2 * 2 ** t))
class Level:
    def __init__(self, url):
        self.url = url.rstrip('/')
        m = json.loads(_get(self.url + '/zarr.json'))
        self.shape = tuple(m['shape']); S = m['chunk_grid']['configuration']['chunk_shape']; self.S = S[0]
        cfg = m['codecs'][0]['configuration']; assert tuple(cfg['chunk_shape']) == (C, C, C), cfg
        assert cfg['codecs'][0]['name'] == 'volcomp'
        self.n = self.S // C; self._idx = {}
    def _index(self, sz, sy, sx):
        k = (sz, sy, sx)
        if k not in self._idx:
            nb = self.n ** 3 * 16 + 4
            b = _get_suffix('%s/c/%d/%d/%d' % (self.url, sz, sy, sx), nb)
            self._idx[k] = None if b is None else np.frombuffer(b[:-4], '<u8').reshape(self.n, self.n, self.n, 2)
        return self._idx[k]
    def chunk(self, cz, cy, cx):
        s = (cz // self.n, cy // self.n, cx // self.n); ix = self._index(*s)
        out = np.zeros((C, C, C), np.uint8)
        if ix is None: return out
        off, nb = ix[cz % self.n, cy % self.n, cx % self.n]
        if off == 0xFFFFFFFFFFFFFFFF or nb == 0: return out
        enc = _get('%s/c/%d/%d/%d' % (self.url, *s), (int(off), int(off + nb - 1)))
        st = _LIB.volcomp_shim_decode(enc, len(enc), out.ctypes.data, out.nbytes)
        if st != 0: raise RuntimeError('volcomp decode status %d' % st)
        return out
    def read(self, z0, z1, y0, y1, x0, x1, threads=16):
        z1, y1, x1 = min(z1, self.shape[0]), min(y1, self.shape[1]), min(x1, self.shape[2])
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
        cs = [(a, b, c) for a in range(z0 // C, (z1 - 1) // C + 1) for b in range(y0 // C, (y1 - 1) // C + 1) for c in range(x0 // C, (x1 - 1) // C + 1)]
        for s in {(a // self.n, b // self.n, c // self.n) for a, b, c in cs}: self._index(*s)
        def job(k):
            a, b, c = k; d = self.chunk(a, b, c)
            za, ya, xa = max(z0, a * C), max(y0, b * C), max(x0, c * C); zb, yb, xb = min(z1, a * C + C), min(y1, b * C + C), min(x1, c * C + C)
            out[za - z0:zb - z0, ya - y0:yb - y0, xa - x0:xb - x0] = d[za - a * C:zb - a * C, ya - b * C:yb - b * C, xa - c * C:xb - c * C]
        with ThreadPoolExecutor(threads) as ex: list(ex.map(job, cs))
        return out
