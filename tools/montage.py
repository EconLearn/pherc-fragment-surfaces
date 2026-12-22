"""montage.py FRAGDIR TAG(F|R) OUT.png [SCALE]: per-layer ink montage, each layer contrast-stretched (p1..p99.7 inside its mask), labelled L<kk>."""
import sys, glob, os, numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
D, T, O = sys.argv[1:4]; S = int(sys.argv[4]) if len(sys.argv) > 4 else 12
fs = sorted(glob.glob(f'{D}/layers/L*/rv3_{T}.png')); tiles = []; stats = []
for f in fs:
    p = np.asarray(Image.open(f))[::S, ::S].astype(np.float32); m = p > 0
    lo, hi = np.percentile(p[m], [1, 99.7]) if m.any() else (0, 1); q = np.clip((p - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    im = Image.fromarray(q).convert('RGB'); ImageDraw.Draw(im).text((8, 8), os.path.basename(os.path.dirname(f)), fill=(255, 80, 80)); tiles.append(im)
    stats.append((os.path.basename(os.path.dirname(f)), float(np.percentile(p[m], 99)) if m.any() else 0))
if not tiles: sys.exit('no layers')
w, h = tiles[0].size; c = 10; r = (len(tiles) + c - 1) // c; M = Image.new('RGB', (c * w, r * h))
for i, t in enumerate(tiles): M.paste(t, ((i % c) * w, (i // c) * h))
M.save(O); print(len(tiles), 'layers', M.size, 'p99 by layer:', ' '.join('%s:%.0f' % s for s in stats))
