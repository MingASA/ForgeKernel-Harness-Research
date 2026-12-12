#!/usr/bin/env bash
set -euo pipefail
dest=${1:-.artifacts/cuda}
mkdir -p "$dest"
base=https://developer.download.nvidia.com/compute/cuda/redist
curl --retry 2 -fsSL "$base/redistrib_13.0.0.json" -o "$dest/manifest.json"
python3 - "$dest/manifest.json" <<'PY' > "$dest/packages"
import json,sys
m=json.load(open(sys.argv[1]))
for k in ('cuda_cccl','cuda_crt','cuda_cudart','cuda_cuobjdump','cuda_nvcc','cuda_nvdisasm','libnvvm'):
    v=m[k]['linux-x86_64']
    print(v['relative_path'],v['sha256'])
PY
while read -r path digest; do
    f="$dest/${path##*/}"
    if ! echo "$digest  $f" | sha256sum --check --status; then
        curl --retry 3 -fsSL "$base/$path" -o "$f"
    fi
    echo "$digest  $f" | sha256sum --check
    tar xJf "$f" -C "$dest" --strip-components=1
done < "$dest/packages"
"$dest/bin/nvcc" --version
