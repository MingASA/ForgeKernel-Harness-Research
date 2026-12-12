# ForgeKernel · 第二阶段

从 [阶段报告](REPORT.md) 或 [可交互的离线图](explore.html) 开始。阶段一的源码、实验数据和框架保持原样。本阶段位于独立 worktree 的 `research/experiment-packages`，起点 `a24bea4`。新增文件仅在 `research/phase2` 下。原始实验与本地工具链只读，新增中间文件在该 worktree 自己的 `.artifacts` 中。

## 离线复核

从仓库根目录执行。使用 Python 3.12、pytest 9.2.0 和 pyelftools 0.33。这里的命令不联系模型服务，不提交 GPU，也不执行候选代码。

```bash
export PYTHONPATH="$PWD/research:$PWD/research/phase2/code"
python -m pytest -q research/phase2/code/test_packages.py
```

以下命令从已提交的记录重算主要派生表，覆盖本阶段对应 CSV 或 HTML。可在副本执行。逐次调用的模型输入输出、历史真机表和编译摘要无需重新产生。

```bash
for step in effects resources2 evaluate triage causal order view; do
    python "research/phase2/code/$step.py" || exit 1
done
```

- [实验登记](PROTOCOL.md) 区分初始设计和见到失败或结果后的探索。候选编号使用 archive，与历史轮数的对应可由 [points.csv](results/points.csv) 和 [原轨迹定位](results/trace_locations.csv) 查找。时间轴和原始数据口径见[上阶段说明](../README.md)。
- [编译域](code/atlas.py) 生成设备源码。阶段一完整缓存默认位于同级 ForgeKernel-research 的 `.artifacts/build`，新 worktree 可复用工具链。历史路径可用 FK_DATA 覆盖，基线编译复制路径可用 FK_BASE_BUILDS 覆盖。全量重建还需同级阶段一生成过的变体缓存。工作树不提交原始 cubin。重建新实验应使用新的输出目录，先按[上阶段步骤](../README.md#重建实验)恢复 CUDA 工具。阶段二顺序为 atlas、panel、hybrid、effects、spelling、resources2、audit。hybrid 和 spelling 用独占创建模式，已有原始表时会拒绝重写。若在新副本重跑，先将旧 results 整体移至备份目录，在该副本中新建 results。失败日志、时间戳和 SHA-256 保存在 JSONL。首次空目录运行 atlas 会创建 results。
- [natural.py](code/natural.py) 仅用原 experiment 中的日志、git 对象和模型轨迹做核查。audit 另需本地新旧映像。ledger 逐字核查检索实验输入，因此也会读取本地 scan 版本的源码。order 完整枚举两批内部顺序。所有程序化筛选规则的独立入口在 [controller.py](code/controller.py)。
- [arena](code/arena.py)、[extensions](code/extensions.py)、[reframe](code/reframe.py)、[overlap](code/overlap.py)、[transfer2](code/transfer2.py)、[strict](code/strict.py) 和 [retrieval](code/retrieval.py) **会实际发起付费模型请求**。默认复核流程不执行这些程序。重跑时用单独副本和新的日志路径，沿用上阶段密钥配置。先生成编译结果再运行，后四个按列出顺序执行。调用时长、缓存输入和响应均有随机性。strict 为字段修正后的试验，原 transfer_trials 不能合并进严格组。
- [资源清单](results/occupancy.csv) 记录两台主机的占用抽样。[dev2 轮询记录](results/gpu-watch.log) 每个 UTC 时间戳后依次为八张卡的已用 MiB。本轮轮询已结束，无自动排队任务。单次 GPU 计划可在已有设备缓存、原数据与 SSH 权限的独占环境运行 `python research/phase2/code/fresh.py --focus` 检查优先清单，去掉 --focus 检查扩展清单。只有明确传入 --run 才提交。沿用上一阶段只读、单卡、无网络临时容器，发现其他计算进程即退。watch.sh 为可选轮询工具，只有本地存在 `.artifacts/gpu.ready` 才会在空闲时运行该脚本。样例见 when-free.sh。已有 `.artifacts/done` 时立即退出。

## 读数约定

- `B/U/S/X` 依次为原始 U1、完整展开、单 warp 前缀、两者组合。每份许可的组合都在已计时集合内，未验证任意自然语言补丁的合成能力。agents 相关脚本使用同一模型作为实验对象。
- seconds 在编译表中为工作进程实际持续时间，模型日志中为 API 墙钟或用 end 减 start 求得。Event 计时不含 warmup、CPU 和独占空闲。对照模型的 GPU 成本来自历史窗口均摊。超预算截断在评分器计算，模型原始请求用量全部保留。
- [清单校验](SHA256SUMS) 覆盖所有原始结果、派生表和报告。可在 research/phase2 中运行 `sha256sum -c SHA256SUMS`。本地新分支保留了实际提示词和代码片段，未自动发布到公开仓库。

## 本轮验证

从暂存索引导出不带 `.artifacts` 的副本，九项离线测试全部通过。依次重算 effects、resources2、evaluate、triage、causal、order、view 后，结果目录和交互图逐字节一致。还在有本地设备缓存和历史源码的研究 worktree 复核了输入重建及 ELF 分段。对 phase2/code 执行 Ruff 的 E4、E7、E9、F、I 检查。2026-12-12 10:06:05 至 10:35:37 UTC 的 61 个 dev2 采样均无空闲卡，dev1 首尾抽样也都有显存占用。
