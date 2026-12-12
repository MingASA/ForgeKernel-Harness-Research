# ForgeKernel 独立研究分支

先读[阶段报告](REPORT.md)，或直接在浏览器打开[交互图表](explore.html)。报告提供实验局限与效应解释。源码基线为 b2c8ae8510e02c28576808910a6b8827721ab7dc，分支为 research/plateau-evidence。原目录中的 experiment 与交付压缩包未用作写入目录。原数据的同级目录没有统一 Git 仓库，本研究建立了单独的本地克隆。

## 最短复核路径

以下命令从研究仓库根目录运行。Python 3.12。第一组只依赖标准库和仓库中已提交的记录，不联网，不调用模型或 GPU。

```bash
python3 research/summary.py
python3 research/chart.py
```

第二组另需原 experiment 目录。若放在研究仓库的同级目录，无需设置 FK_DATA。verify 读取历史工作树的指定提交，重建模型请求，核对可见编辑、组合和上卡清单。history 还核验关键轮次的交付源码和真实复验事件。二者会在本研究目录重建相应的派生表。对原始历史只读。

```bash
export FK_DATA="$(realpath ../experiment)"
python3 research/history.py
python3 research/verify.py
```

独立尝试一次分支提案。输出目录必须是新目录。challenge 不编译、不执行、不提交，也不修改当前工作树里的任何算子。只接受以本次源码 SHA 为父本的已完成回答。两项编辑可交换时另输出组合。

```bash
D="$FK_DATA/parallel/down-w4a8/forge_archive/candidates"
OUT=$(mktemp -d)
python3 research/challenge.py "$D/042/kernel.cu" "$OUT/i20"
python3 research/challenge.py "$D/043/kernel.cu" "$OUT/i21" --reply research/results/repeat/down-21-retire-0.json
python3 research/challenge.py "$D/056/kernel.cu" "$OUT/i38" --reply research/results/repeat/down-38-retire-0.json
```

[四份补丁](patches/)保留原行号和实际代码。i20 基于 042，i21 两份基于 043，i38 基于 056。基树必须按内容匹配。plan.json 标为 unvalidated 的新提案须通过目标任务的实际验证，文本可交换不保证程序正确。原工作流的完整候选一旦各自提交真机都要各自计轮。

## 配置改动

研究选项默认关闭。历史实验特有的 SM90a、余弦门和代理参数拆到 [h200.patch](h200.patch)，避免改变上游通用任务入口。需要还原该部署时在额外的试验副本执行 `git apply --check research/h200.patch` 和 `git apply research/h200.patch`。旧账本通过 EXPERIMENT_LEDGER 条件加载，需要把本仓库 research 加入 PYTHONPATH，并给新实验指定全新账本路径。不要把这个变量指向已有归档。离线脚本、图表和 H200 重放入口均不需要对工作树应用补丁。

|位置|开关|行为和限制|
|---|---|---|
|loop.toml 的 [loop]|g5_trial = true|收到新 G5 后，以该段第一次独立、正确、同集群且有门控读数的 KEEP 为界。之后撤销强制复用配方，保留原 locus。复用行不算。EXPERIMENT_NCU_DISABLED=1 时改用静态检查和设备实测。该实现近似保范围组，获益的段外提案仍通过研究脚本隔离生成|
|同上|confirmed_patch = true|补丁裁决时两侧初读冠军均有合格复验才使用中位数。只读本进程已有事件，重启后可能无法触发。没有替换全部停止、选树或复验逻辑|
|新生成的评测卡环境|FK_STABLE_CUDA_NAME=1|在已审查的自包含 CUDA 翻译单元上使用稳定暂存名。跳过显式相对 include、路径宏、调试和行信息等情形。头文件内隐式文件名依赖等仍需人工检查。不复用成绩，不改变精度门|

## 实验索引

|目录或脚本|内容|
|---|---|
|[PROTOCOL.md](PROTOCOL.md)|分阶段问题、探索后追加项和主分母。后登记的消融保留原始失败|
|[results/down.csv](results/down.csv)、[history.json](results/history.json)|按会话标识追到原目录 forge_archive/agent_turns 的 prompt.txt 和 jsonl。i 为状态行，r 是修订轮，archive 是源码号|
|[handoff](handoff/README.md)|教师与学生的请求、会话、角色、交接审计，逐事件重放补丁判决|
|[probes](probes/README.md)|完整探针备选、实际代码路径、构建与计时、臂序及敏感性分析|
|[literature](literature/README.md)|论文、实现链接和研究假设，另有低成本计时的分组回放|
|[results/cubin.csv](results/cubin.csv)、[emitted.csv](results/emitted.csv)|设备编译指纹、分入口资源、静态指令计数。离线替代头仅用于 device 编译|
|[results/scores.csv](results/scores.csv)、[budget.csv](results/budget.csv)|每次请求的执行结果、累计 token 和时间。live、off、long、repeat、scope 内的 JSON 含可见答案、提示与父本哈希、时间和 usage。不含 API 凭证及隐藏思考正文|
|[results/gpu](results/gpu/)|逐实验输入清单、原始读数、隔离日志、退出码。pilot、confirm、transfer、replication 是 Graph，eager2 是完整 Torch 入口。eager、cross 两个非零退出保留排错记录|
|[measurements.csv](results/measurements.csv)、[gpu.csv](results/gpu.csv)、[contrasts.csv](results/contrasts.csv)|逐形状逐种子测量、各样本全格聚合、同批配对比较。精度失败的单元不计时，缺一格整组不打分|
|[results/checks](results/checks/)|初次测试、固定上游对照、诊断环境和独立测试的结果|

## 重建实验

建议在额外研究副本中重新生成，会刷新同名派生表和本地编译缓存。解释器环境可用 pytest、pyelftools、zstandard。本次版本依次为 9.2.0、0.33、0.26.0。API 请求与硬件重测均与以下离线步骤分离。

```bash
python3 -m venv .venv
.venv/bin/pip install pytest pyelftools zstandard
source .venv/bin/activate
bash research/cuda.sh
python research/compile.py
python research/score.py
python research/variants.py
python research/factor.py
python research/combine.py
python research/transfer.py
python research/emitted.py
python research/handoff/audit.py
python research/handoff/paired.py
python research/probes/replay.py
python research/literature/shadow.py
python research/verify.py
```

cuda.sh 从 NVIDIA 获取带 SHA-256 校验的 13.0.0 redistributable。已有同版本 NVCC 时可设 NVCC 为绝对路径，nvdisasm 应与其同目录。CPU 动作用法如下。

```bash
python research/short_loop.py "$D/042/kernel.cu" --limits '{"down_kernelILi8E":85,"down_kernelILi24E":128}' --output "$OUT/fast.cu"
```

再生成请求需手工启动 live.py seal 和 live.py run。程序会向原基座 API 发送合成任务源码及历史前缀并产生计费。程序从本机原项目配置取凭证。不要向封包加入评测结果。每次实验使用干净的输出目录，已有文件会跳过。默认 live 为 2 次 6144，off 用 --thinking off，long 用 --reps 1 --cap 24576，后两者用 --dest 指定独立目录。replicate.py 和 scope.py 复用首轮封包。原始单轮答案没有随机种子保证，复现口径是相同输入与分布，不能要求逐字相同。改动样本后要重新审核 GPU 清单。

已有审核清单只匹配本次回复。下列命令给出真机测量口径，执行会消耗 H200，只能使用有权限且空闲的设备。脚本使用原 H200 实验的 SSH 别名和已有容器镜像，独立临时目录、无网络、只读挂载，遇到其他计算进程时停止自己的容器。每次新标签的输出独立，不能覆盖旧批次。实际复跑前先检查清单里的 SHA 和 ABI。summary.py 使用报告对应的固定标签，其他标签可经 summary.gpu(label) 单独读取。

```bash
python research/gpu_run.py fresh-confirm --set confirm --rows research/results/reviewed.csv --seeds 91337 100019 113117
python research/gpu_run.py fresh-rep --set new --rows research/results/rep_checked.csv --seeds 190001 200003 210011
python research/gpu_run.py fresh-transfer --set new --rows research/results/transfer.csv --seeds 160001 170029 180007
python research/full_run.py fresh-eager
python research/gpu_run.py fresh-scope --set new --rows research/results/scope_checked.csv --seeds 250007 260003 270001
python research/full_run.py fresh-cross --replicate
```

## 测试环境与原始失败

未改动时间行为的第一轮为 1,945 通过、15 跳过、23 失败。当时仍保留历史实验的专用启动参数和 SM90 目录，缺少 Torch，两类专用改动现已移到 h200.patch。固定上游在同一批 23 个测试里也有 8 项失败。侦察用例把高精度 time.time 与文件 mtime 直接比较，本机在 /tmp 连续 25 次立即写入的 mtime 都落后，微小负差会把本轮写入当作旧文件。随后装 Torch 的整轮测试在约 90% 后中断，没有完整摘要。保留这些限制，不把诊断配置的通过数写成默认环境的全绿结果。

在轻量无 Torch 环境跑了以下诊断。recon_latency 只在测试中把 FakeBackend 的可调用模拟回复延后 25 ms，未改运行时钟、判据或产物。1,981 通过，15 跳过，2 项显式分出。再在 Torch CPU 环境对两项依赖、研究新增、CUDA 加载和回放测试做独立验证，52 项全部通过。两组测试有重叠。

```bash
python -m pytest -q -p research.recon_latency --deselect tests/test_correctness_monitor.py::test_load_entry_hands_the_kernel_to_the_monitor_hook --deselect tests/test_launch.py::test_deny_urls_and_modules_reach_the_policy_the_guards_and_the_fence
python -m pytest -q tests/test_trial_evidence.py tests/test_leaderboard_cuda_student.py tests/test_correctness_monitor.py::test_load_entry_hands_the_kernel_to_the_monitor_hook tests/test_launch.py::test_deny_urls_and_modules_reach_the_policy_the_guards_and_the_fence research/handoff research/probes research/literature research/test_challenge.py
```

[中断后的资源检查](results/checks/availability.log)逐次记录 UTC 与 dev2 各张卡的已用 MiB，空行表示当次没有获取有效设备数据。此文件只用于解释为什么没有继续占用设备。未配置后续后台任务。
