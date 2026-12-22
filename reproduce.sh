#!/bin/bash
# Reproduce the fragment surfaces + Reader V3 ink maps for one fragment on one Linux GPU box (tested: Ubuntu 24.04, 1x NVIDIA L4, 8 vCPU, 32 GB RAM).
# usage: sudo bash reproduce.sh FRAG VOLNAME        e.g.  PHerc1482p 20261201174606-8.139um-1.65m-99keV-masked.zarr
#                                                           PHerc0608p 20261205092544-8.139um-1.65m-99keV-masked.zarr
# Input: the public volcomp mirror https://dl.ash2txt.org/community-uploads/forrest/volcomp/<FRAG>/volumes/<VOLNAME>/ (read over HTTPS, nothing downloaded in bulk).
# Output: out/<FRAG>/{p0_top,p0_bottom}/ (outer faces) and out/<FRAG>/layers/Lkk/ (sandwich layers): tifxyz x/y/z.tif + rv3_F.png / rv3_R.png, plus montages.
set -eu; F=$1; VOL=$2; H=$(pwd)/work; T=$(cd "$(dirname "$0")" && pwd)/tools; mkdir -p $H/logs
# 1) system packages (villa's vc_reader C++ build needs these; Ubuntu 22.04's blosc2/libtiff are too old)
apt-get update -qq && apt-get install -y -qq python3-venv python3-dev build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev \
  libzstd-dev zlib1g-dev nlohmann-json3-dev libblosc-dev libblosc2-dev liblz4-dev libxxhash-dev libssl-dev libtiff-dev libjpeg-dev libpng-dev \
  libdeflate-dev libbz2-dev libboost-dev libsqlite3-dev libopencv-dev libopencv-contrib-dev
[ -d $H/concurrentqueue ] || git clone -q --depth 1 --branch v1.0.4 https://github.com/cameron314/concurrentqueue.git $H/concurrentqueue
(cd $H/concurrentqueue && cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/usr/local && cmake --install build)
# 2) Python env, villa @6e4076b1 (Reader V3 inference + vc_reader), volcomp decoder (SuperOptimizer/volume-compressor @81f65196, MIT)
[ -x $H/venv/bin/python ] || python3 -m venv $H/venv
$H/venv/bin/pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
$H/venv/bin/pip install -q "numpy>=2" scipy "zarr>=3" numcodecs tifffile pillow pyyaml einops timm huggingface_hub cachetools pynrrd
[ -d $H/villa ] || { git clone -q https://github.com/ScrollPrize/villa.git $H/villa && git -C $H/villa checkout -q 6e4076b1ad1258564ba8ffc658e43b81f7ecacf9; }
CMAKE_ARGS=-DCMAKE_CUDA_ARCHITECTURES=89 $H/venv/bin/pip install $H/villa/vc_reader      # 89 = L4/Ada; use your GPU's arch
[ -d $H/volcomp ] || { git clone -q https://github.com/SuperOptimizer/volume-compressor.git $H/volcomp && git -C $H/volcomp checkout -q 81f651964a93c059561775adb4178ba8a2a48248; }
sed 's#../volcomp.h#volcomp.h#' $H/volcomp/python/volcomp_shim.c > $T/volcomp_shim.c && cp $H/volcomp/volcomp.h $T/ && gcc -O3 -mavx2 -mfma -shared -fPIC -o $T/libvolcomp.so $T/volcomp_shim.c -lm
PY=$H/venv/bin/python; export PYTHONPATH=$H/villa/vesuvius/src VOLCOMP_LIB=$T/libvolcomp.so OMP_NUM_THREADS=8 RV3_ALL=1
$PY -c "from huggingface_hub import hf_hub_download as d; d('domenicor046/reader-v3','reader-v3.pth',revision='39f626e595304c35c6ef574ffc0b6cc1e0ed44cb')"
# 3) outer faces (foam/papyrus boundary), then the face reads at +8 vx
O=$H/out/$F; mkdir -p $O
CENTERS=8 STK=/dev/shm/frag/$F NW=24 $PY $T/frag_surf.py $F $VOL $O > $H/logs/faces.log 2>&1
for t in p0_top p0_bottom; do $PY $T/rv3f.py /dev/shm/frag/$F/$t/stk_c8.npy /dev/shm/frag/$F/$t/mask.npy $O/$t/rv3_c8; rm -f /dev/shm/frag/$F/$t/stk_c*.npy; done
# 4) sandwich layers: render (background) and Reader V3 per layer as stacks appear
SD=$H/stk/$F; mkdir -p $SD
MAXQ=2 GROUP=6 NW=24 RT=4 $PY $T/frag_layers.py $F $VOL $O $SD > $H/logs/layers.log 2>&1 & RP=$!
while true; do f=$(ls $SD/L[0-9][0-9].npy 2>/dev/null | head -1)
  if [ -z "$f" ]; then { [ -f $SD/RENDER_DONE ] || ! kill -0 $RP 2>/dev/null; } && break; sleep 10; continue; fi
  k=$(basename $f .npy); mkdir -p $O/layers/$k; $PY $T/rv3f.py $f $SD/mask.npy $O/layers/$k/rv3; rm -f $f; done
wait $RP
# 5) montages
for t in F R; do $PY $T/montage.py $O $t $O/MONTAGE_V3_$t.png 12; done
echo "done: $O"
