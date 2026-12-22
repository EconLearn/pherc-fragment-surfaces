"""frag_surf.py FRAG VOLNAME OUTDIR : full-surface outer-face segmentation of a flat multi-layer fragment (public CT, Forrest volcomp mirror).
S1  level-3 (65 um; env LV) papyrus mask (CT > THR after 3^3 mean; foam ~89 flat, papyrus ~130 MEASURED on 0608p L0), 3D components = pieces.
S2  per piece and face (top = min y, bottom = max y; stack normal ~ y, MEASURED on L4 slices): coarse height field h(z,x) at L2, hole-filled + smoothed.
S3  L0 deep render along the inward normal, D = -32..+44 vx, 1 px = 1 L0 voxel in (z, x); per-pixel face = the foam->papyrus crossing (5-px smoothed CT > THR) nearest the coarse face,
    median/gauss smoothed; mesh = coarse + offset * n. tifxyz (x/y/z.tif, step 4 vx, scale 0.25, -1 = missing) + 17-plane stacks centred at face + C for C in CENTERS.
Writes stacks as OUTDIR/<piece>_<face>/stk_c<C>.npy (uint8 17 x H x W) for rv3f.py, then deletes nothing (caller cleans)."""
import sys, os, json, time, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcz
FRAG, VOL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
THR = float(os.environ.get('THR', 108)); CENTERS = [int(c) for c in os.environ.get('CENTERS', '4,8,12').split(',')]
MINAREA_CM2 = float(os.environ.get('MINAREA', 0.3)); D0, D1 = -32, 44
BASE = 'https://dl.ash2txt.org/community-uploads/forrest/volcomp/%s/volumes/%s/' % (FRAG, VOL)
os.makedirs(OUT, exist_ok=True); t0 = time.time()
def say(*a): print('%6.0fs' % (time.time() - t0), *a, flush=True)
# ---- S1
LV = int(os.environ.get('LV', 3)); K = 2 ** LV
L2 = vcz.Level(BASE + str(LV)); v2 = L2.read(0, L2.shape[0], 0, L2.shape[1], 0, L2.shape[2], threads=24); say('L%d' % LV, v2.shape)
m = ndi.uniform_filter(v2, 3) > THR; del v2
m = ndi.binary_opening(m, iterations=1)
lab, n = ndi.label(m); sz = np.bincount(lab.ravel()); sz[0] = 0
um2 = (K * 8.139e-4) ** 2  # cm2 per L2 column
pieces = []
for k in np.argsort(sz)[::-1][:12]:
    if sz[k] == 0: break
    pm = lab == k; cols = pm.any(1); a = cols.sum() * um2
    if a < MINAREA_CM2: continue
    pieces.append((k, pm, cols, a))
say('pieces', [(int(k), round(a, 2), int(sz[k])) for k, _, _, a in pieces])
L0 = vcz.Level(BASE + '0')
NW = int(os.environ.get('NW', max(2, (os.cpu_count() or 4) - 2)))
def tile_job(j):
    a, b, h, n_, vv, Z0_, X0_, D_ = j
    zg, xg = np.mgrid[Z0_ + a:Z0_ + a + h.shape[0], X0_ + b:X0_ + b + h.shape[1]].astype(np.float32)
    pz = zg[None] + D_[:, None, None] * n_[0][None]; py = h[None] + D_[:, None, None] * n_[1][None]; px = xg[None] + D_[:, None, None] * n_[2][None]
    sel = vv[None].repeat(len(D_), 0)
    lo = [max(0, int(np.floor(q[sel].min())) - 1) for q in (pz, py, px)]; hi = [int(np.ceil(q[sel].max())) + 2 for q in (pz, py, px)]
    box = L0.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], threads=4)
    s_ = ndi.map_coordinates(box, [pz - lo[0], py - lo[1], px - lo[2]], order=1, mode='constant', cval=0)
    return a, b, np.where(sel, s_, 0).astype(np.uint8)
summary = []
for pi, (k, pm, cols, area) in enumerate(pieces):
    Y = np.arange(pm.shape[1])[None, :, None]
    top = np.where(pm, Y, 10 ** 6).min(1).astype(np.float32); bot = np.where(pm, Y, -1).max(1).astype(np.float32)
    zz, xx = np.nonzero(cols); zr = (zz.min(), zz.max() + 1); xr = (xx.min(), xx.max() + 1)
    thick = np.where(cols, bot - top + 1, 0)
    say('piece', pi, 'L2 box z', zr, 'x', xr, 'area cm2 %.2f' % area, 'thick L0 vx median %.0f' % (K * np.median(thick[cols])))
    for face, H, sgn in (('top', top, +1), ('bottom', bot, -1)):
        tag = 'p%d_%s' % (pi, face); od = os.path.join(OUT, tag); os.makedirs(od, exist_ok=True)
        valid = cols.copy(); Hf = np.where(valid, H, np.nan)
        # robust smoothing: median then masked gaussian at L2
        Hm = ndi.median_filter(np.where(valid, H, 0), 5); Hm = np.where(valid, Hm, 0)
        w = ndi.gaussian_filter(valid.astype(np.float32), 2); Hs = ndi.gaussian_filter(Hm, 2) / np.maximum(w, 1e-6)
        # L0 grid of the face: rows z, cols x, step 1 L0 voxel, over the piece box
        Z0, Z1, X0, X1 = K * zr[0], K * zr[1], K * xr[0], K * xr[1]
        Hh, Ww = Z1 - Z0, X1 - X0
        say(tag, 'grid', Hh, Ww)
        hc = ndi.zoom(Hs[zr[0]:zr[1], xr[0]:xr[1]] * K + (K - 1) / 2, K, order=1)[:Hh, :Ww]          # L2 index -> L0 y (centre of the 4-voxel cell)
        vm = ndi.zoom(valid[zr[0]:zr[1], xr[0]:xr[1]].astype(np.uint8), K, order=0)[:Hh, :Ww].astype(bool)
        vm = ndi.binary_erosion(vm, iterations=8)
        gz, gx = np.gradient(ndi.gaussian_filter(hc, 6))
        # inward normal in (z,y,x): surface y = h(z,x) -> n ~ (-dh/dz, 1, -dh/dx) * sgn
        nrm = np.stack([-gz, np.ones_like(hc), -gx], 0); nrm /= np.linalg.norm(nrm, axis=0, keepdims=True); nrm *= sgn
        D = np.arange(D0, D1 + 1, dtype=np.float32); deep = np.zeros((len(D), Hh, Ww), np.uint8)
        TZ, TX = 128, 512
        jobs = [(a, b, hc[a:a + TZ, b:b + TX].copy(), nrm[:, a:a + TZ, b:b + TX].copy(), vm[a:a + TZ, b:b + TX].copy(), Z0, X0, D) for a in range(0, Hh, TZ) for b in range(0, Ww, TX) if vm[a:a + TZ, b:b + TX].any()]
        import multiprocessing as mp
        with mp.get_context('fork').Pool(NW) as pool:
            for i, (a, b, s) in enumerate(pool.imap_unordered(tile_job, jobs, chunksize=1)):
                deep[:, a:a + s.shape[1], b:b + s.shape[2]] = s
                if i % 50 == 0: say(tag, 'render tiles %d/%d' % (i, len(jobs)))
        if False:
            pass
        # per-pixel face: the foam->papyrus crossing nearest the coarse face (D = 0)
        first = np.full((Hh, Ww), -1, np.float32)
        for a in range(0, Hh, 256):
            a0, a1 = max(0, a - 4), min(Hh, a + 260)
            ab = ndi.uniform_filter(deep[:, a0:a1].astype(np.float32), (1, 5, 5))[:, a - a0:a - a0 + min(256, Hh - a)] > THR
            rise = np.concatenate([ab[:1], ab[1:] & ~ab[:-1]], 0)            # foam->papyrus transitions along the inward normal
            cost = np.where(rise, np.abs(D)[:, None, None] + np.where(np.arange(len(D))[:, None, None] < len(D) - 4, 0, 99), 1e9)  # nearest to the coarse face
            first[a:a + ab.shape[1]] = np.where(rise.any(0), cost.argmin(0), -1); del ab, rise, cost
        ok = vm & (first >= 0)
        off = np.where(ok, D[np.clip(first, 0, None).astype(int)], 0).astype(np.float32)
        offm = ndi.median_filter(off, 15); wv = ndi.gaussian_filter(ok.astype(np.float32), 4)
        offs = ndi.gaussian_filter(np.where(ok, offm, 0), 4) / np.maximum(wv, 1e-6)
        say(tag, 'face offset vx: median %.1f p5 %.1f p95 %.1f, ok %.3f' % (np.median(offs[ok]), np.percentile(offs[ok], 5), np.percentile(offs[ok], 95), ok.mean()))
        # stacks: plane j of window c = deep at D = off + c + (j - 8)
        for c in CENTERS:
            st = np.zeros((17, Hh, Ww), np.uint8)
            for j in range(17):
                q = (offs + c + (j - 8)) - D0; i0 = np.clip(np.floor(q).astype(int), 0, len(D) - 2); f = q - np.floor(q)
                val = deep[i0, np.arange(Hh)[:, None], np.arange(Ww)[None]] * (1 - f) + deep[i0 + 1, np.arange(Hh)[:, None], np.arange(Ww)[None]] * f
                st[j] = np.where(ok, np.clip(np.round(val), 0, 255), 0).astype(np.uint8)
            sd = os.path.join(os.environ.get('STK', '/dev/shm/frag/' + FRAG), tag); os.makedirs(sd, exist_ok=True); np.save(os.path.join(sd, 'stk_c%d.npy' % c), st)
        # tifxyz mesh at step 4 (scale 0.25), face position
        import tifffile
        sl = (slice(0, Hh, 4), slice(0, Ww, 4)); zg, xg = np.mgrid[Z0:Z1:4, X0:X1:4].astype(np.float32)
        fz = zg + offs[sl] * nrm[0][sl]; fy = hc[sl] + offs[sl] * nrm[1][sl]; fx = xg + offs[sl] * nrm[2][sl]
        okm = ok[sl]
        for nm, arr in (('x', fx), ('y', fy), ('z', fz)): tifffile.imwrite(os.path.join(od, nm + '.tif'), np.where(okm, arr, -1).astype(np.float32))
        json.dump({'type': 'seg', 'format': 'tifxyz', 'scale': [0.25, 0.25], 'uuid': '%s_%s' % (FRAG, tag), 'volume': VOL,
                   'note': 'outer face of a fragment piece; image px (row, col) of ink maps = L0 (z - %d, x - %d); vertex (r, c) = image px (4r, 4c)' % (Z0, X0)},
                  open(os.path.join(od, 'meta.json'), 'w'))
        np.save(os.path.join(od, 'mask.npy'), ok); np.save(os.path.join(os.environ.get('STK', '/dev/shm/frag/' + FRAG), tag, 'mask.npy'), ok)
        a_cm2 = ok.sum() * (8.139e-4) ** 2
        summary.append(dict(tag=tag, z0=int(Z0), x0=int(X0), H=int(Hh), W=int(Ww), area_cm2=round(float(a_cm2), 3), off_median=float(np.median(offs[ok]))))
        say(tag, 'done area cm2 %.2f' % a_cm2)
        del deep
json.dump(summary, open(os.path.join(OUT, 'SURF.json'), 'w'), indent=1, default=int); say('ALL DONE', summary)
