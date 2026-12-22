"""rv3f.py STACK.npy MASK.npy OUTPREFIX : public Reader V3 (domenicor046/reader-v3 @39f626e5, sha ea405417), frozen, villa infer (ScrollPrize/villa @354acffb),
hann blend, overlap 0.5, optional --tta-mirror (env RV3_TTA=1), on a 17-plane stack (plane 8 = the chosen centre). F = inward order, R = reversed.
Writes OUTPREFIX_F.png / _R.png (uint8, 0 outside mask). Temp files in /dev/shm."""
import sys, os, shutil, functools, numpy as np, zarr, tifffile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
st, mk, pre = sys.argv[1:4]
TTA = bool(os.environ.get('RV3_TTA'))   # set RV3_TTA=1 for --tta-mirror (mean of 4 passes)
from vesuvius.ink_detection.inference import infer as I
_tw = I.images.TiffWriter
I.images.TiffWriter = functools.wraps(_tw)(lambda *a, **k: _tw(*a, **{**k, 'compression': 'none'}))
CK = os.environ.get('CKPT', '/root/.cache/huggingface/hub/models--domenicor046--reader-v3/snapshots/39f626e595304c35c6ef574ffc0b6cc1e0ed44cb/reader-v3.pth')
V17 = np.load(st); M = np.load(mk); assert V17.shape[0] == 17 and V17.shape[1:] == M.shape, (V17.shape, M.shape)
T = '/dev/shm/rv3f_%d' % os.getpid(); os.makedirs(T, exist_ok=True); mp = T + '/mask.tif'; tifffile.imwrite(mp, M.astype(np.uint8) * 255)
print('stack', V17.shape, 'mask %.3f' % M.mean(), flush=True)
for tag, vol in (('F', V17), ('R', np.ascontiguousarray(V17[::-1]))):
    if os.path.exists(f'{pre}_{tag}.png'): continue
    zp = T + '/sv.zarr'; shutil.rmtree(zp, ignore_errors=True); g = zarr.open_group(zp, mode='w', zarr_format=2); g.create_array(name='0', shape=vol.shape, chunks=(17, 256, 256), dtype=np.uint8)[:] = vol
    o = T + f'/p_{tag}.tif'
    a = [zp, CK, o, '--mask-path', mp, '--overlap', '0.5', '--blend-mode', 'hann', '--batch-size', '8', '--num-workers', '0', '--no-compile'] + (['--tta-mirror'] if TTA else [])
    if os.path.exists(o): os.remove(o)
    print('infer', tag, flush=True); I.main(a); p = tifffile.imread(o)
    p = p if p.dtype == np.uint8 else np.clip(np.round(p.astype(np.float32) / max(float(p.max()), 1e-6) * 255), 0, 255).astype(np.uint8)
    p = np.where(M, p, 0).astype(np.uint8); Image.fromarray(p).save(f'{pre}_{tag}.png'); v = p[M]
    print('saved', tag, p.shape, 'range %d-%d mean %.1f p99 %.0f' % (v.min(), v.max(), v.mean(), np.percentile(v, 99)), flush=True)
shutil.rmtree(T, ignore_errors=True)
