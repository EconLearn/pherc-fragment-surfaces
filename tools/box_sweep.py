"""box_sweep.py FRAG VOL FACEDIR OUT r0 r1 c0 c1 KFROM KTO STEP : fine depth sweep of one box of a sandwich layer stack (same geometry as frag_layers.py:
layer k centre = F_top + (k + 0.5) / N * (F_bot - F_top), 17 planes along u). Writes OUT/k<k>/stk.npy + OUT/mask.npy for rv3f.py."""
import sys, os, json, numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcz
FRAG, VOL, FD, OUT = sys.argv[1:5]; r0, r1, c0, c1 = map(int, sys.argv[5:9]); KF, KT, ST = map(float, sys.argv[9:12])
N = json.load(open(f'{FD}/LAYERS.json'))['N']; os.makedirs(OUT, exist_ok=True)
def face(d):
    X = np.stack([tifffile.imread(f'{FD}/{d}/{c}.tif') for c in 'zyx'], 0).astype(np.float32); v = X[0] >= 0
    idx = ndi.distance_transform_edt(~v, return_distances=False, return_indices=True); return X[:, idx[0], idx[1]]
Mt = np.load(f'{FD}/p0_top/mask.npy'); Mb = np.load(f'{FD}/p0_bottom/mask.npy'); H, W = Mt.shape
up = lambda A: np.stack([ndi.zoom(a, 4, order=1)[:H, :W] for a in A], 0)[:, r0:r1, c0:c1]
Ft = up(face('p0_top')); Fb = up(face('p0_bottom')); M = (Mt & Mb)[r0:r1, c0:c1]
V = Fb - Ft; T = np.linalg.norm(V, axis=0); U = V / np.maximum(T, 1e-6); np.save(f'{OUT}/mask.npy', M)
L0 = vcz.Level('https://dl.ash2txt.org/community-uploads/forrest/volcomp/%s/volumes/%s/0' % (FRAG, VOL)); J = np.arange(-8, 9, dtype=np.float32)
for k in np.arange(KF, KT + 1e-6, ST):
    C = Ft + (k + 0.5) / N * V; P = C[:, None] + J[None, :, None, None] * U[:, None]
    lo = [max(0, int(np.floor(P[i][:, M].min())) - 1) for i in range(3)]; hi = [int(np.ceil(P[i][:, M].max())) + 2 for i in range(3)]
    box = L0.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], threads=16)
    s = ndi.map_coordinates(box, [P[i] - lo[i] for i in range(3)], order=1, mode='constant', cval=0)
    d = f'{OUT}/k{k:05.2f}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/stk.npy', np.where(M[None], s, 0).astype(np.uint8))
    print('k %.2f depth from top median %.0f vx' % (k, np.median(((k + 0.5) / N * T)[M])), flush=True)
