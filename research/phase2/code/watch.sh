#!/usr/bin/env bash
set -u
while [[ ! -f .artifacts/done ]]; do
   date -u +%FT%TZ
   if timeout 18 ssh -o ConnectTimeout=7 -o BatchMode=yes gpu-H200-dev2-borrow 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null | awk '/^[0-9]+$/ {a[++i]=$1;if($1<100)ok=1}END{for(j=1;j<=i;j++)printf "%s%d",(j>1)?",":"",a[j];print "";exit !ok}'; then
      if [[ -f .artifacts/gpu.ready ]];then
         bash .artifacts/gpu.ready
      fi
   fi
   for n in {1..24};do [[ -f .artifacts/done ]] && exit 0; sleep 1;done
done
