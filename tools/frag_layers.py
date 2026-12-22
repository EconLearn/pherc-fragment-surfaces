"""frag_layers.py FRAG VOLNAME FACEDIR STKDIR : 'sandwich' inner-layer surfaces of a flat compressed fragment stack.
Faces = the traced outer faces (FACEDIR/p0_top, p0_bottom tifxyz, step 4, from frag_surf.py). Per (z, x) column the stack runs from F_top to F_bot;
N = round(median thickness / SP) layers at t_k = (k + 0.5) / N (proportional to local thickness, the sandwich assumption); each layer gets a 17-plane
window along u = (F_bot - F_top) / |.|, 1 vx apart, centred on the layer. Layer stacks are written one at a time to STKDIR/L<kk>.npy (+ mask.npy),
with back-pressure (at most MAXQ files waiting for the reader), plus tifxyz meshes of every layer centre to FACEDIR/layers/L<kk>/.
SP (default 12 vx) < one 17-plane window, so every depth of the stack is inside at least one window whatever the true layer pitch."""
import sys, os, json, time, glob, numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcz
FRAG, VOL, FD, SD = sys.argv[1:5]
SP = float(os.environ.get('SP', 12)); G = int(os.environ.get('GROUP', 6)); MAXQ = int(os.environ.get('MAXQ', 2)); NW = int(os.environ.get('NW', 14))
BASE = 'https://dl.ash2txt.org/community-uploads/forrest/volcomp/%s/volumes/%s/' % (FRAG, VOL)
os.makedirs(SD, exist_ok=True); t0 = time.time()
def say(*a): print('%6.0fs' % (time.time() - t0), *a, flush=True)
def face(d):
    X = np.stack([tifffile.imread(f'{FD}/{d}/{c}.tif') for c in 'zyx'], 0).astype(np.float32); v = X[0] >= 0
    idx = ndi.distance_transform_edt(~v, return_distances=False, return_indices=True)        # fill holes by nearest valid vertex before upsampling
    X = X[:, idx[0], idx[1]]
    return X, v
Xt, vt = face('p0_top'); Xb, vb = face('p0_bottom')
Mt = np.load(f'{FD}/p0_top/mask.npy'); Mb = np.load(f'{FD}/p0_bottom/mask.npy'); M = Mt & Mb; H, W = M.shape
up = lambda A: np.stack([ndi.zoom(a, 4, order=1)[:H, :W] for a in A], 0)
Ft = up(Xt); Fb = up(Xb); del Xt, Xb
V = Fb - Ft; T = np.linalg.norm(V, axis=0); M &= T > 2 * SP; U = V / np.maximum(T, 1e-6)
N = int(round(np.median(T[M]) / SP)); say('grid', H, W, 'valid %.3f' % M.mean(), 'thickness median %.0f p5 %.0f p95 %.0f' % (np.median(T[M]), *np.percentile(T[M], [5, 95])), 'layers', N)
json.dump(dict(N=N, SP=SP, H=H, W=W, thick_median=float(np.median(T[M]))), open(f'{FD}/LAYERS.json', 'w'))
np.save(f'{SD}/mask.npy', M)
L0 = vcz.Level(BASE + '0'); J = np.arange(-8, 9, dtype=np.float32)
def tile_job(j):
    a, b, ks, ft, v_, u_, m_ = j          # ft (3,h,w) top face, v_ = F_bot - F_top, u_ unit, m_ mask
    tk = (np.array(ks, np.float32) + 0.5) / N
    C = ft[:, None] + tk[None, :, None, None] * v_[:, None]                       # (3, g, h, w) layer centres
    P = C[:, :, None] + J[None, None, :, None, None] * u_[:, None, None]           # (3, g, 17, h, w)
    sel = np.broadcast_to(m_, P.shape[1:])
    if not m_.any(): return a, b, np.zeros(P.shape[1:], np.uint8)
    lo = [max(0, int(np.floor(P[i][sel].min())) - 1) for i in range(3)]; hi = [int(np.ceil(P[i][sel].max())) + 2 for i in range(3)]
    box = L0.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], threads=int(os.environ.get('RT', 2)))
    s = ndi.map_coordinates(box, [P[i] - lo[i] for i in range(3)], order=1, mode='constant', cval=0)
    return a, b, np.where(sel, s, 0).astype(np.uint8)
import multiprocessing as mp
TZ, TX = 128, 512
import threading
def queue_group(ks, out):
    for i, k in enumerate(ks):
        while len(glob.glob(f'{SD}/L*.npy')) >= MAXQ: time.sleep(10)
        np.save(f'{SD}/L{k:02d}.tmp.npy', out[i]); os.replace(f'{SD}/L{k:02d}.tmp.npy', f'{SD}/L{k:02d}.npy')
        od = f'{FD}/layers/L{k:02d}'; os.makedirs(od, exist_ok=True); tk = (k + 0.5) / N
        C = Ft[:, ::4, ::4] + tk * V[:, ::4, ::4]; mk = M[::4, ::4]
        for nm, ax in (('x', 2), ('y', 1), ('z', 0)): tifffile.imwrite(f'{od}/{nm}.tif', np.where(mk, C[ax], -1).astype(np.float32))
        json.dump({'type': 'seg', 'format': 'tifxyz', 'scale': [0.25, 0.25], 'uuid': f'{FRAG}_L{k:02d}', 'volume': VOL, 'layer': k, 'of': N,
                   'note': 'sandwich layer: t=(k+0.5)/N between the traced top and bottom faces; same pixel frame as p0_top'}, open(f'{od}/meta.json', 'w'))
        say('layer', k, 'queued')
qt = None
for g0 in range(0, N, G):
    ks = [k for k in range(g0, min(N, g0 + G)) if not os.path.exists(f'{FD}/layers/L{k:02d}/z.tif') and not os.path.exists(f'{SD}/L{k:02d}.npy')]
    if not ks: continue
    out = np.zeros((len(ks), 17, H, W), np.uint8)
    jobs = [(a, b, ks, Ft[:, a:a + TZ, b:b + TX].copy(), V[:, a:a + TZ, b:b + TX].copy(), U[:, a:a + TZ, b:b + TX].copy(), M[a:a + TZ, b:b + TX].copy())
            for a in range(0, H, TZ) for b in range(0, W, TX) if M[a:a + TZ, b:b + TX].any()]
    with mp.get_context('fork').Pool(NW) as pool:
        for i, (a, b, s) in enumerate(pool.imap_unordered(tile_job, jobs, chunksize=1)):
            out[:, :, a:a + s.shape[2], b:b + s.shape[3]] = s
    say('group', ks, 'rendered', len(jobs), 'tiles')
    if qt is not None: qt.join()                     # at most one group waiting in RAM while the next renders
    qt = threading.Thread(target=queue_group, args=(ks, out)); qt.start(); del out
if qt is not None: qt.join()
open(f'{SD}/RENDER_DONE', 'w').write('ok'); say('ALL LAYERS RENDERED', N)
