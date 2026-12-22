# Surfaces through PHerc1482p and PHerc0608p: outer faces and every inner layer, as tifxyz

Forrest posted new 8.139 µm reconstructions of several detached fragments in December 2026. This release covers two of them, end to end:

| fragment | volume | outer faces | inner layers | layer area | ink |
|---|---|---|---|---|---|
| PHerc1482p | 20261201174606 | top + bottom, 19.4 cm² each | 50, through a 4.9 mm stack (median) | ~19 cm² each, ~970 cm² total | nothing legible; one isolated mark (L10) and one faint row of blobs (L17), neither proven to be ink |
| PHerc0608p | 20261205092544 | top + bottom, 15.4 cm² each | 75, through a 7.3 mm stack (median) | ~15.3 cm² each, ~1,150 cm² total | nothing legible |

PHerc1482p also has a small second piece (`p1_top`, `p1_bottom`, about 0.5 cm² each). Only its two faces are traced; it has no inner layers and isn't in the areas above.

Layer areas are the valid fraction of each layer grid times the pixel area (8.139 µm pixels).

## What was made
1. **Outer faces.** Each fragment sits in a foam case. Foam reads as a flat ~89 and papyrus as ~130 with heavy texture, so a 65 µm mask separates them cleanly. For every (z, x) column the top and bottom of the papyrus piece give a coarse height field. A full-resolution render along the inward normal (−32…+44 voxels) then moves each pixel to the foam→papyrus crossing nearest the coarse face. The faces are exported as tifxyz at 4 voxels (scale 0.25, −1 = missing). Rendered at 1 voxel, they show a sharp papyrus fibre grid.
2. **Inner layers ("sandwich").** Per column, layer *k* of *N* sits at t = (k + 0.5)/N between the two traced faces, with N = median thickness / 12 voxels. Each layer gets a 17-plane window along the face-to-face direction. At the median thickness the spacing (12 voxels) is less than one window (17), so neighbouring windows overlap.
3. **Ink.** Public Reader V3 (`domenicor046/reader-v3`, sha256 ea405417…), frozen, run through villa's inference (hann blend, overlap 0.5). Our own run used a local villa commit that was never public; its `vesuvius/` and `vc_reader/` folders are identical to those of the public commit 354acffb, which `reproduce.sh` now uses. Each layer was read in both depth orders (F and R), because nothing here establishes which side carries the writing.

## Result, stated plainly
**I can't read any text on any face or layer of either fragment.** The maps are mostly papyrus fibre grid and scattered speckle.

**There is one isolated mark, in PHerc1482p layer L10. It is not proven to be ink, and nothing around it is legible.** It is about 4 mm wide, with two or three uprights hanging from a crossbar, and it looks letter-like. I'm not naming a letter. See `figures/PHerc1482p_L10_candidate_mark.png` (raw reader output, one shared grey scale). Box: L10 map rows 3500-4600, cols 1400-2900.

For it:
- Public Reader V3 and Reader V4 both draw the same shape.
- With Reader V3 it holds from k = 10.0 to 10.5 in quarter-layer steps (k is the layer number, so k = 10 is L10).
- A control box of the same size, 15.5 mm further along the same depth, shows no such shape and is darker. 99th percentile of the map (mirror-TTA passes at k = 10.25), mark box v control box: V3 F 196 v 120, V3 R 187 v 135, V4 F 172 v 101, V4 R 158 v 104.

Against it:
- **It shows up in both depth orders (F and R).** Ink on one side of a sheet would normally favour one order.
- **The depth range is short:** k = 10.0 to 10.5 is only about 6-7 voxels (~55 µm), and the 17-plane windows at those steps overlap heavily. One layer up or down, the same box shows different shapes.
- **The box isn't unusually bright.** On the plain (no-TTA) layer maps I compared it with 2,600 half-overlapping boxes of that size (50 layers, F and R together). By 99th percentile, 105 of the 2,600 are at least as bright as its F map (193) and 186 at least as bright as its R map (187). By area above 150 instead, the counts are 34 and 184. Only the shape stands out, and I judged that by eye.
- **It was picked after looking through all 50 layers.** With that much speckle, some letter-like shapes are expected by chance. I haven't measured how often.
- V3 and V4 read the same CT on the same surface, so they aren't independent evidence. The control is a single box.
- L10 is a sandwich layer, not a traced sheet. A per-sheet trace here is the test that would settle it.

**There is also one faint row of about six blobs in PHerc1482p layer L17**, over ~2 cm. It isn't proven to be ink either, I can't read anything in it, and I didn't follow it up.

## Known limits
- **Folded interiors.** The sandwich layers follow the two outer faces, not the true papyrus sheets. Where the interior is folded or crumpled (seen in 1482p), one layer cuts across several sheets. Per-sheet tracing (surface-model predictions plus a joint fit, as in qual's PHerc1756p Sandwich V5 release) is the right next step for ink.
- **No sheet-seat QA.** The layers are not traced sheets, so sheet-seat and duplicate-wrap metrics do not apply as is.
- **One reader (V3), no TTA on the full layers.** Reader V4 and mirror TTA were run only on the L10 box.

## Files
- `tools/`: `vcz.py` (volcomp zarr v3 reader over HTTPS; `reproduce.sh` fetches the MIT decoder it needs), `frag_surf.py` (faces), `frag_layers.py` (sandwich layers), `rv3f.py` (frozen Reader V3 call), `montage.py`, `box_sweep.py` (fine depth steps through one box; used for the L10 mark).
- `reproduce.sh`: one fragment on one GPU box. git and Hugging Face sources are pinned; torch/torchvision are pinned (2.11.0 / 0.26.0, cu128); the other pip packages are unpinned (tested 20 Dec 2026). About 10 min for the faces and ~2.5 h for 75 layers on 1× L4. Network reads dominate.
- `figures/PHerc1482p_L10_candidate_mark.png`: the isolated mark at k = 10.25, Reader V3 and V4, both depth orders.
- Per-layer montages are not included; `reproduce.sh` makes them for both fragments.
- Attached to this GitHub release: `PHerc1482p_segmentation.tar` and `PHerc0608p_segmentation.tar`, plus `SHA256SUMS`. Segmentation only: outer faces and every inner layer as tifxyz (`x.tif`, `y.tif`, `z.tif`, `meta.json`). `SHA256SUMS` lists every file inside them. Full-resolution ink maps are not included; `reproduce.sh` rebuilds them.

## Redo the L10 check
After `reproduce.sh PHerc1482p ...`, with its environment variables set:
```
python tools/box_sweep.py PHerc1482p 20261201174606-8.139um-1.65m-99keV-masked.zarr work/out/PHerc1482p box 3500 4600 1400 2900 8 12 0.25
RV3_TTA=1 python tools/rv3f.py box/k10.25/stk.npy box/mask.npy box/k10.25/v3
```
The control box is cols 3300-4800. For Reader V4, set `CKPT`. The published `reader-v4.pth` didn't load in villa at this commit, so I used a stripped inference copy of it.

## Coordinates
- Ink PNG pixel (row, col) = L0 voxel (z − z0, x − x0). (z0, x0) = (0, 672) for 1482p (its small piece p1: (3600, 5376)) and (384, 616) for 0608p.
- Mesh vertex (r, c) = PNG pixel (4r, 4c). Mesh values are absolute L0 (x, y, z).

## Licence
Surfaces and figures: CC BY-NC 4.0. Scripts: MIT.

## Credits
CT reconstructions and the volcomp format by Forrest (SuperOptimizer). Reader V3 and V4 by domenicor046. Inference and reader code: ScrollPrize/villa. The whole-fragment approach follows qual's PHerc1756p Sandwich V5 release.
