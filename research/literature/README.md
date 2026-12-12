# 研究对照｜一次实验究竟验证了什么

文献和公开实现核查截至 2026-12-11。下文按 arXiv 所列实际提交或修订日期记录论文版本，开源代码链接固定到本次阅读的提交。除文中明确说明的本地回放，外部结论均来自作者的论文或实现，未在当前 H200 任务上复现。

**最值得验证的判断是，Agent 可能已经知道某个改动没有生效，但驱动仍把它当作一条新实验，并再次要求执行同一个方向。** 性能停滞和信息停滞可以分别出现。例如完整候选变慢，仍可能排除一个瓶颈假设。候选正确且出现更快的计时，若改动在当前形状根本没有执行，这个计时也不能验证所声称的机制。

据此做了一个[独立的 H200 计时回放](SHADOW.md)。在首测均用 12 条读数时，单测一个 M 容易错过跨形状收益。三个 M 各测一组可在同源历史流里保留更多早期突破。这个结果约束了“先便宜筛、再充分验证”的实现方式。

## 1. 平台期应当按什么计数

[ForgeKernel 论文 §3.2–3.5，2026-11-03](https://arxiv.org/abs/2611.04998v1) 已明确区分知识条目通过独立验证、当前实现满足机制条件、里程碑通过验收。计时停滞、计划耗尽和无法通过验收都可能触发架构修订。批评它没有机制验证会错过真正的问题。代码界面更能解释为何某些轨迹的实际执行偏离设计。

| 上游代码的具体行为 | 对这组实验的含义 |
|---|---|
| [detect_plateau](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/src/forgekernel/loop/parse.py#L657-L681) 比较最近三个有计时的记录与更早的最好值，默认要求时延改善超过 1.5%。[调用处](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/src/forgekernel/loop/driver.py#L2962-L2982) 只看当前段，未完成的组合改动可延后判停。 | 有记录的行和独立测量不一一对应。复用读数可能推进判停，而同一轮内测过的若干完整变体又可能完全不进入窗口。两类偏差方向相反，不能统一解释为触发过早。 |
| [未改动树的复用](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/src/forgekernel/loop/driver.py#L2511-L2559) 比较新提交与本次起点的改动路径，在已有正确 KEEP 的同集群树上复用读数。 | A→B→A 的最后一步改动了代码，当前相邻差分不能证明它回到历史 A。需要跨轮识别恢复操作，保留源代码谱系和计时来源。 |
| [G5 处置](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/src/forgekernel/loop/driver.py#L6780-L6799) 生成重排指令，[Student 提示](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/src/forgekernel/loop/driver.py#L935-L946) 在上下文字段存在时再次注入。 | 重复注入本身未必有害。要问首次落实后得到的证据是否改变下一步的行动空间，特别是原验收依赖的观测通道不可用时。 |

[AutoKernel，2026-03-22](https://arxiv.org/abs/2603.21331v1) 从模型多算子优化出发。公开版 [`_should_move_on`](https://github.com/RightNow-AI/autokernel/blob/49302f8b0ec97afc6f087e082e67766f556471fd/orchestrate.py#L302-L335) 依据连续回退、接近理论峰值、耗时或基线加速比转向下一个算子。[阈值](https://github.com/RightNow-AI/autokernel/blob/49302f8b0ec97afc6f087e082e67766f556471fd/orchestrate.py#L41-L46) 中连续回退为 5，[记录逻辑](https://github.com/RightNow-AI/autokernel/blob/49302f8b0ec97afc6f087e082e67766f556471fd/orchestrate.py#L498-L528) 把慢、持平、运行失败及超时都计入这个数。跨算子分配时间时是一条可测试的基线。面对单个算子，正确性修复、等价编译和真实变慢需要的下一步完全不同，而且 ForgeKernel 的 KEEP 也可能变慢。直接比较两个系统的“回退率”会混淆定义。

[Kernel Forge，2026-06-02](https://arxiv.org/abs/2607.24762v1) 与 OpenBMB ForgeKernel 是不同项目。前者的 [`choose_optimization`](https://github.com/TheJoshBrod/KernelForge/blob/c4706eebb52dc0482f63984aef5cb7d8af884176/src/optimizer/core/mcts.py#L334-L390) 随访问次数展开新分支，跳过访问够多且子树未胜过自身的节点。[`uct_score`](https://github.com/TheJoshBrod/KernelForge/blob/c4706eebb52dc0482f63984aef5cb7d8af884176/src/optimizer/core/types.py#L65-L75) 的利用项优先用子树最优值，[`select_n_distinct`](https://github.com/TheJoshBrod/KernelForge/blob/c4706eebb52dc0482f63984aef5cb7d8af884176/src/optimizer/core/mcts.py#L412-L439) 排除正在处理的节点 ID。这里有两个迁移陷阱。子树最优值可能随采样增多而受幸运计时支配。不同节点也可能编译为相同代码。先验证“访问次数换成独立测量次数”能否改善路由，再考虑引入整棵树。

## 2. 发现相同机器码后，应该如何更新搜索

[早在 PLDI 2004，Kulkarni 等 §4.2–4.4](https://www.ittc.ku.edu/~kulkarni/CARS/papers/pldi04.pdf#page=4) 就区分搜过的优化序列、实际触发生效的序列、完全相同的结果和近似等价代码。他们对 RTL 做校验并复用历史性能，最优解要完整评测。把重复编译识别视作研究创新并不充分。当前可研究的是，**当修改被编译器消去，是否应解除 Teacher 对该实现手法的持续要求，同时保留其性能目标和适用范围**。

[KernelPro v2，2026-08-08，§3.3–4.2、附录 D](https://arxiv.org/abs/2606.26453v2) 已将指令级检查、瓶颈分类、分支搜索和跨轮记忆组合在一起。实现思想中最有用的部分是把“存在 spill”与“spill 存在并拖慢当前路径”区分开。它还为失败节点保留修复机会，连续修复失败后才关闭分支。作者报告记忆在前 10 轮的优势仅为趋势（p=0.072），不足以证明多存摘要会改善终点。这里应该直接检验接收到证据之后的动作。

磁盘缓存提供了具体审查标准。[Triton `check_disk_cache`](https://github.com/triton-lang/triton/blob/bc04fcf55a05acbc9497efdbbea4a7c16e1e17aa/python/triton/runtime/autotuner.py#L190-L229) 的键包含编译系统、目标、函数、环境、调优键和配置列表，存在不可序列化的 pre-hook 时放弃该磁盘命中。[`run` 与 `prune_configs`](https://github.com/triton-lang/triton/blob/bc04fcf55a05acbc9497efdbbea4a7c16e1e17aa/python/triton/runtime/autotuner.py#L232-L328) 还把调用参数、dtype、提前剪枝和性能模型排序分开。

迁移到 CUDA C++ 完整候选，至少要区分三件事。

1. **同一实现。** 对照宿主侧 dispatch、grid、动态共享内存、参数、准备路径、目标设备及实际装载二进制。离线 cubin 完全相同仅是设备侧证据。尚未覆盖宿主侧时，可以提示检查，不能据此签发正确性或替代正式评测。
2. **意图已经实现。** 预先指定受影响的形状、入口和可检查的变化，例如等待指令与下一次发射的距离。如果改动仅影响另一个模板实例，当前形状仍没有检验假设。反之，二进制不同也可能仅是元数据变化。
3. **测量能回答问题。** 正确性、对照稳定性和效果方向分别记录。复验同一源码可以降低不确定性，恢复较好的父节点可以为下一次修改服务。应将动作记为复验或恢复，避免把它解释成又一次独立的重排失败。

## 3. 预算应该投给哪种反馈

[有效反馈计算 EFC v2，2026-06-24，附录 F](https://arxiv.org/abs/2605.29682v2) 区分可用、非冗余、能被后续保留的反馈。在线估计仅用前缀，按单位成本的预期边际收益选动作。该框架已经覆盖“多给信息、少做无用功”的一般主张。在这里，可以把“KB 样例通过”“目标代码发生改变”“配对计时支持假设”分别映射为三个可观测事件。不能用未来五轮是否突破作当前路由特征，也不应按后来是否刷新纪录决定当时一次诊断是否合理。

[Snell 等，2024-08-06，§4](https://arxiv.org/abs/2408.03314v1) 在推理任务上按难度选择串行修订和并行搜索，区分有答案的难度估计与验证器近似，校准本身有成本。[TALE v6，2026-10-16](https://arxiv.org/abs/2412.18547v6) 发现提示中给出的预算与真实 Token 消耗可以非单调。[CoBa v2，2026-08-10](https://arxiv.org/abs/2608.07424v2) 把生成、验证、停止作为竞争同一份推理预算的选择。三项研究均不能直接给出 CUDA 的最佳思考长度。可迁移的实验是固定模型、输入和总额度，把一次长推理与若干短编辑加编译反馈对照，分别报告首次可编译率、有效新实现率、每个正确候选成本和保留的真机收益。不能只按生成代码条数选胜方。

[HarnessTax，2026-12-03](https://arxiv.org/abs/2612.05657v1) 在通用编码任务上观察到重复发送工具定义、系统提示和历史上下文是主要开销来源之一。[Fan 等，2026-09-17](https://arxiv.org/abs/2609.20804v1) 通过逐项消融发现，压缩上下文对紧窗口尤其有帮助，规划对不同模型的作用也不同。因此 Teacher 成本至少要拆开计算缓存输入、未缓存输入、输出及请求耗时。若要检验重复提示的作用，使用**相同上下文长度但更新证据状态**的对照，将“读得更少”与“停止重复已失效的指令”分开。

## 4. 自动化科研可以迁移哪些实验约束

[AI Scientist-v2，2025-04-10](https://arxiv.org/abs/2504.08066v1) 的 [`_select_parallel_nodes`](https://github.com/SakanaAI/AI-Scientist-v2/blob/e248f3b4cc49bf583d675087da232282754b1bdc/ai_scientist/treesearch/parallel_agent.py#L1931-L2051) 先尝试生成初稿，对可调试叶节点限制修复深度。调参与消融阶段可固定此前最佳父节点；常规改进则优先考虑尚未处理的树。对 ForgeKernel，最小迁移是在同一已知正确的父实现上分别运行“只撤销旧指令”“只补充编译证据”和二者组合。这样能区分提示词服从性、证据可见性和两者交互。

[OpenEvolve 的评测级联](https://github.com/algorithmicsuperintelligence/openevolve/blob/45c483e456c2bff496af2b524965a3ca699ad94e/openevolve/evaluator.py#L753-L837) 先执行第一阶段，再决定是否继续，单独保存超时和异常。[特征坐标计算](https://github.com/algorithmicsuperintelligence/openevolve/blob/45c483e456c2bff496af2b524965a3ca699ad94e/openevolve/database.py#L1197-L1235) 可由评测器提供特征，缺省时部分维度依赖代码长度和多样性。若将来需要保留不同方向，优先按真实路径与跨形状收益区分。长度相仿的两个提交可能有不同同步结构，反之亦然。先在小样本中验证特征与后续改进的关系，以免为维护档案再增加一轮模型调用。

[Vesper，2026-05-13，§5–6](https://arxiv.org/abs/2605.15221v1) 在圆堆积任务上比较高投入的编码 Agent 和大量单次生成。它说明少而深的尝试值得作为对照，但模型、验证器与工具环境也不同。算子实验可以固定模型后只改变每个假设能买到的编译和计时次数，并保留前缀曲线。在本次[筛选回放](SHADOW.md)中，84 种首测组合在终点全都没有损失，前缀却可以相差近 6%。若只奖励终点，选择器可能学不到及时保留突破的价值。

## 建议的判别顺序

先做两项低复杂度对照。第一，检验已落实过一次的具体实现指令是否需要继续强制执行，保留所针对的性能问题。若新实现变多却编译错误增多，或静态指标更好但配对时延没变，均不能认定获得性能突破。第二，保持全形状正确性检查，在计时阶段改变采样覆盖面，抽样复查被淘汰者。只有当实际节省了端到端时间且有价值候选的漏检率可控，才值得把省下的预算投入更多分支或更长推理。两项都可以在原 Teacher 和 Student 的模型权重不变时执行。
