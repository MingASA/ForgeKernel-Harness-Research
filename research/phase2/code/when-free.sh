if ! grep -qx 0 research/phase2/results/gpu/fresh-*/exit.txt 2>/dev/null && [[ $(find research/phase2/results -name exit.txt|wc -l) -lt 3 ]];then
PYTHONPATH=research .artifacts/python/bin/python research/phase2/code/fresh.py --run --focus
fi
