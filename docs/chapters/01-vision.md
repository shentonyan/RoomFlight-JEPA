# 视觉 JEPA 的发展线索与复现证据

**看一段无人机视频，能认出它正在接近门、能预测向左打杆后的视野、能选择一个不会撞门的动作，分别需要不同的证据。** 这三件事对应特征提取、动作条件预测和闭环决策。Meta 的研究把它们分阶段推进。下面按首次公开年份组织，数值取自原作者论文或模型表。本项目没有重新训练这些大型模型。

## 一条时间线，四种实验

| 年份与工作 | 训练时给模型什么 | 模型需要回答什么 | 直接验证能力的实验 |
|---|---|---|---|
| 2022 [自主机器智能构想](https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf) | 感知、行动、目标等信息的概念设计 | 如何在多层抽象上预测和计划 | 研究提案，尚无统一系统跑分 |
| 2023 [I-JEPA](https://arxiv.org/abs/2301.08243) | 一张图的可见区域和目标位置 | 被遮住的区域应该具有什么特征 | 冻结图像编码器，训练分类器 |
| 2024 [V-JEPA](https://arxiv.org/abs/2404.08471) | 同一视频片段的可见时空块 | 遮挡部分可能发生了什么 | 用冻结视频特征辨认动作 |
| 2025 [V-JEPA 2](https://arxiv.org/abs/2506.09985) | 大量视频和静态图像 | 能否学到可迁移的运动和语义信息 | 动作识别、动作预判、接语言模型后的视频问答 |
| 2025 [V-JEPA 2-AC](https://arxiv.org/html/2506.09985v1) | 视频、机械臂状态和动作，部署时另给目标图 | 如果执行这个动作，之后更接近目标吗 | 真实机械臂的闭环操作 |
| 2026 [V-JEPA 2.1](https://arxiv.org/html/2603.14482v3) | 被遮挡和可见的位置、多层特征、更大规模图像视频混合数据 | 能否同时保留全局语义和局部空间结构 | 深度、分割、动作预判、机械臂操作及开环地面导航 |

本章追踪 Meta 视觉主线。沿着[官方仓库的发布记录及权重表](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)，本次检索能核实到的最新一代为 2.1。名称相近的第三方模型需另查作者、训练目标和权重。

## 2022　世界模型和决策器各自做什么

Yann LeCun 在 [《A Path Towards Autonomous Machine Intelligence》](https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf) 中提出一套含感知、世界模型、代价、行动、短期记忆和配置器的系统。联合嵌入预测架构（Joint Embedding Predictive Architecture，JEPA）承担其中的关系预测。分层版本 H-JEPA 的动机是允许不同尺度的预测忽略不同细节。

以过门为例，下一小段时间的预测需要保留门框边缘与相机相对位移。几秒后的预测可能只关心是否进了正确的房间。若只学习「亮灯房间」这个类别，动作头可能失去左右偏差。若要求精确预测墙面每一处反光，模型又得花代价解释与动作无关的变化。**需要保留哪些细节取决于决策要求。** 这是从提案得到的工程假说，必须通过对应任务的测试验证。

用方便比较各代模型的记号，把观测记为 $x$，待预测对象记为 $y$，条件记为 $u$。一个简化的匹配代价为

$$
E(x,y,u)=D\!\left(P_\phi(E_\theta(x),u),\ T_{\bar\theta}(y)\right).
$$

$E_\theta$ 把可见信息压缩成特征，$T_{\bar\theta}$ 提供训练所需的目标特征，$P_\phi$ 预测目标，$D$ 衡量差异。图像预训练里的 $u$ 可以只是缺失块坐标。动作条件模型才把真实控制量放进条件。若还要选动作，需要给定目标、比较候选轨迹、处理约束，并在执行后重新观测。单独最小化这个代价还可能出现所有输入映射到同一向量的退化解。

## 2023　I-JEPA 从一张图学习空间关系

[Assran 等的论文第 3 节及图 3](https://arxiv.org/pdf/2301.08243) 给出了一个很容易写错的细节。目标编码器先读取**完整图像**，再从输出中取走与目标块对应的向量。模型如果先把目标图裁下来再编码，这些向量就看不到周围的门框和走廊，学习任务已经改变。在线编码器则只能读取去掉目标块之后的上下文。

论文示例采样 4 个目标块，单块面积占原图 15% 至 20%，宽高比在 0.75 至 1.5 之间。先选一块面积占 85% 至 100% 的上下文，再剔除与目标重叠的部分。两个面积范围不能直接相减，多个目标块之间可能重叠。预测器通过可学习的掩码向量和位置编码知道要预测哪里。

对第 $i$ 个目标块 $B_i$，令 $\hat t_{ij}$ 表示第 $j$ 个位置的预测，$t_j$ 为完整图像上的目标特征。原文的平方距离和目标网络更新可以写为

$$
\mathcal L=\frac{1}{m}\sum_{i=1}^{m}\sum_{j\in B_i}
\left\|\hat t_{ij}-\operatorname{sg}(t_j)\right\|_2^2,
\qquad
\bar\theta\leftarrow\tau\bar\theta+(1-\tau)\theta .
$$

$\operatorname{sg}$ 表示目标分支停止反向传播，第二个式子是指数移动平均（EMA）。**论文公式与公开代码存在差别。** [训练脚本的目标、损失和更新](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py#L293-L338) 对目标通道做层归一化，使用 `F.smooth_l1_loss`。其默认逐元素损失在 $|e|<1$ 时为 $e^2/2$，其余为 $|e|-1/2$。这会限制大误差的梯度。复现实验应记录采用哪一版、怎样归一化和平均。

下面的教学函数展示索引顺序。假设一个样本有多个目标块，每块选 $K$ 个位置，索引张量形状为 $B\times m\times K$。`pred` 的维度为 $B\times m\times K\times D$。函数只覆盖损失计算，掩码采样、在线前向与 EMA 在外部完成。

```python
import torch
import torch.nn.functional as F

def patch_loss(pred, full_target, ids):
    # full_target: [B, N, D], ids: int64 on the same device
    with torch.no_grad():
        t = F.layer_norm(full_target, (full_target.shape[-1],))
        b = torch.arange(t.shape[0], device=t.device)[:, None, None]
        target = t[b, ids]
    if pred.shape != target.shape:
        raise ValueError("Patch order or feature dimension mismatch")
    return F.smooth_l1_loss(pred, target)
```

[论文表 1](https://arxiv.org/pdf/2301.08243#page=5) 的 ImageNet-1K 线性评估冻结了主干网络。预训练 300 轮的 ViT-H/14、224 像素输入得到 79.3% 的 Top-1 准确率，ViT-H/16、448 像素输入达到 81.1%。两者的图块大小与分辨率都改变了。论文还报告前一规模的预训练用时低于 1,200 个 A100 GPU 小时。该预算对应大模型表征学习，不能用来估计本仓库 18M 策略的训练时间。

## 2024　V-JEPA 里的「预测」可能用到了同一时段的其他画面信息

[Bardes 等的第 3 节](https://arxiv.org/pdf/2404.08471#page=4) 把视频切成 $2\times16\times16$ 的时空块。以 16 帧、$224\times224$ 为例，不含特殊标记时，输入有 $8\times14\times14=1568$ 个位置。短程掩码取 8 个各占画面约 15% 的块的并集，长程掩码取 2 个各占约 70% 的块的并集。原文报告平均遮挡率约 90%。目标网络看完整片段，预测器用 L1 距离回归隐藏位置的特征。

这类任务允许网络同时利用某个时刻周围未遮挡的区域，以及其他时刻的信息。若要测试无人机在 $t$ 时能否预测 $t+h$，必须把策略输入严格截到 $t$，避免未来帧通过视频切块、插值或预处理进入上下文。两帧组成的一个时空块若跨越截断点，单靠后面加注意力掩码也无法消除这次泄漏。

[官方模型与注意力探针表](https://github.com/facebookresearch/jepa/tree/51c59d518fc63c08464af6de585f78ac0c7ed4d5) 包含在 VideoMix2M 上以全局批量 3,072 训练 90,000 步的权重。将约 630M 参数的 ViT-H/16 主干冻结，另训练小型注意力读出模块，在 384 像素输入下得到 Kinetics-400 的 81.9% 和 Something-Something V2（SSv2）的 72.2%。探针使用任务标签，视频预训练阶段没有使用这些标签。官方还另训条件扩散解码器把预测特征可视化。漂亮的解码画面只能作为辅助观察，输出还受解码器自身的先验影响。

## 2025　V-JEPA 2 与 2-AC 的训练分工

### 第一阶段，扩大被动观察的范围

[V-JEPA 2 的数据表 1](https://arxiv.org/html/2506.09985v1#S2.T1) 列出 VideoMix22M 的组成。超过一百万小时的视频与约一百万张图像一起使用。表中采样率是训练抽取概率，和各库原始样本数的占比不同。

| 来源 | 论文列出的样本量 | 训练采样率 | 对预测任务的意义 |
|---|---:|---:|---|
| Something-Something V2 | 16.8 万 | 5.6% | 日常物体操作 |
| Kinetics | 73.3 万 | 18.8% | 多类人体动作 |
| HowTo100M | 110 万 | 31.8% | 教程中的连续操作 |
| YT-Temporal-1B 筛选子集 | 1,900 万 | 18.8% | 扩大一般视频覆盖 |
| ImageNet | 100 万 | 25.0% | 静态外观，图像复制为相同帧 |

[作者发布的探针结果](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md#evaluation-attentive-probes) 中，ViT-g/16、384 像素版在 SSv2 上的 Top-1 为 77.3%，Diving48 为 90.2%。EPIC-KITCHENS-100（EK100）动作预判用 Recall@5，报告值 39.7。它衡量前五个候选对真实动作的召回，与分类 Top-1 的口径不同。论文的视频问答结果还引入语言模型及对齐训练。把三类结果合在一起称为「理解物理世界的准确率」会掩盖评估协议的差异。

### 第二阶段，让已执行动作进入训练记录

[原文第 3 节与图 6](https://arxiv.org/html/2506.09985v1#S3) 冻结视频编码器，利用 DROID 数据中不足 62 小时的机器人交互学习新的动作条件预测器。这里「无标注」仍然要求动作和机械臂末端状态与视频对应，只是无需成功标签或逐任务的奖励标注。预测器是约 300M 参数的 Transformer，有 24 层、16 个注意力头、隐藏维数 1,024。块因果注意力允许同一时刻的图像块互相通信，禁止看到未来时刻。

令 $z_t$ 为视觉特征图，$s_t$ 为机械臂末端状态，$a_t$ 为动作。训练包含两种误差。第一种在每一步使用真实历史，第二种让模型在两步内经历自己的预测误差。下面省去部分历史索引和归一化细节。

$$
\mathcal L_{\mathrm{TF}}=\frac1T\sum_{t=1}^{T}
\left\|P_\phi(z_{1:t},s_{1:t},a_{1:t})-z_{t+1}\right\|_1 ,
\qquad
\mathcal L_{\mathrm{roll}}=
\left\|\hat z_{3}^{\,\mathrm{roll}}-z_3\right\|_1 .
$$

前者叫教师强制（teacher forcing），后者滚动预测时将第一次得到的 $\hat z_2$ 喂回模型。总目标是两项之和。论文给出教师强制的示例长度 $T=15$。[官方 DROID 配置](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/configs/train/vitg16/droid-256px-8f.yaml) 另列出 `dataset_fpcs: [8]`、4 FPS 和 `auto_steps: 2`。对齐复现时要记录使用的配置及送入网络后的张量形状，不能把片段帧数、训练转移数、规划步数混用。

### 第三阶段，把预测转成决策

给定目标图像编码 $z_g$，控制器用交叉熵方法（Cross-Entropy Method，CEM）从候选动作序列中寻找末端特征距离最小的方案。这里的交叉熵方法指迭代采样优化器。条件和状态更新细节省略后，其目标可写成

$$
a_{t:t+H-1}^{*}=\arg\min_{a_{t:t+H-1}}
\left\|\hat z_{t+H}(a_{t:t+H-1})-z_g\right\|_1 .
$$

优化器采样一批序列、保留低代价样本、更新采样分布，再重复若干轮。只执行首个动作，然后重新观察并规划。这就是模型预测控制（Model Predictive Control，MPC）。[原文第 4 节](https://arxiv.org/html/2506.09985v1#S4) 对抓取后再放置还提供了两张中间目标图和最终目标图，按预定时间步切换。研究者也试过多种相机位置才确定实验布置。因此「零样本」指没有针对新部署实验室再训练，系统仍需要目标、传感器布置和控制接口。

[论文表 2](https://arxiv.org/html/2506.09985v1#S4.T2) 中每个实验室每项 10 次。两实验室平均值与单个实验室的结果应分开读取。

| V-JEPA 2-AC | 到达目标 | 抓杯 | 抓盒 | 抓放杯 | 抓放盒 |
|---|---:|---:|---:|---:|---:|
| 实验室 1 | 100% | 70% | 30% | 80% | 80% |
| 实验室 2 | 100% | 60% | 20% | 80% | 50% |
| 两地平均 | 100% | 65% | 25% | 80% | 65% |

抓杯与抓放杯的目标设置、执行流程不同，表中两个成功率不能当成同一条串联流程的条件概率。目标特征距离也没有直接约束碰撞风险。把这种设计拿到过门仿真中，需要另测动作可行性、延迟、目标对齐误差和实际碰撞率。

## 2026　V-JEPA 2.1 为局部几何增加学习信号

[2.1 论文第 2 节](https://arxiv.org/html/2603.14482v3#S2) 针对一个实际困难。能够把整段视频分到正确动作类别的特征，可能把细小的几何差异一起抹掉。门框离相机还有多少距离、视野边缘那条窄缝在哪里，都需要保留位置细节。作者增加了可见位置的误差，并对多个中间层也施加监督。图像和视频改用各自的输入分块模块，主干共享。VisionMix-163M 中图像部分扩展到约 1.42 亿张。

记遮挡位置为 $M$、可见位置为 $C$、第 $i$ 个位置的特征 L1 误差为 $e_i$。以下是[原文式 1 至 3](https://arxiv.org/html/2603.14482v3#S2.E2) 在单个层级上的简写。

$$
\mathcal L_{\mathrm{dense}}
=\frac1{|M|}\sum_{i\in M}e_i+
\frac1{|C|}\sum_{i\in C}
\frac{\lambda}{\sqrt{d_{\min}(i,M)}}e_i .
$$

距离以时空块为单位，从一个可见位置量到最近的遮挡位置。距离分别为 1 和 4 时，权重分别是 $\lambda$ 和 $\lambda/2$。这是对遮挡边界附近细节的偏好。若对整幅特征图先做平均池化，便无法直接应用这种位置加权。

[原论文表 1](https://arxiv.org/html/2603.14482v3#S2.T1) 的顺序消融展示了局部任务和全局任务间的权衡。表格数值按该表抄录，正文个别数字略有出入。前几行采用消融实验的训练预算，首行不同于上一节完整预训练的大模型。

| 顺次改变的训练条件 | SSv2 准确率 ↑ | NYUv2 深度 RMSE ↓ | ADE20K 分割 mIoU ↑ |
|---|---:|---:|---:|
| 2.0 配方起点 | 72.8 | 0.682 | 22.2 |
| 增加上下文损失 | 62.5 | 0.474 | 33.8 |
| 再做多层预测 | 72.1 | 0.463 | 38.6 |
| 再扩大混合数据 | 72.6 | 0.418 | 40.8 |
| 再分离图像与视频的输入模块 | 72.6 | 0.415 | 41.4 |
| 再扩大模型 | 76.1 | 0.365 | 47.1 |
| 再加高分辨率降学习率阶段 | 77.7 | 0.307 | 47.9 |

上下文损失使分割平均交并比多了 11.6 个点，动作分类准确率同时少了 10.3 个点。多层预测才把动作分类拉回接近起点。最后一行包含整套改动。**只看最后一行会高估单项损失的独立贡献。**

在更直接的预测评估里，[原文表 4](https://arxiv.org/html/2603.14482v3#S3.T4) 报告 Ego4D 短期物体交互预判的综合平均精度均值（mAP）为 7.71，对交互对象、位置与时间均有要求。[表 5](https://arxiv.org/html/2603.14482v3#S3.T5) 的 EK100 动作预判按类别平均计算 Recall@5。2.1 的 2B 版取得 40.8，同为 1B 时却是 2.1 得 38.4、2.0 得 39.7。两种基准都在猜测视频中人物的后续行为，不能直接衡量选择一种动作对环境的影响。

动作控制也有类似问题。[论文表 6](https://arxiv.org/html/2603.14482v3#S3.T6) 在单张 A100 上对每种技能评估 10 个任务，以下取抓杯一列。

| 模型 | 每轮候选数 × 迭代轮数 | 时域 | 每次规划用时 | 抓杯成功 |
|---|---:|---:|---:|---:|
| 2.0 | 800 × 10 | 1 | 3 秒 | 6/10 |
| 2.1 | 800 × 10 | 1 | 3 秒 | 7/10 |
| 2.1 | 300 × 15 | 8 | 14 秒 | 8/10 |

固定单步规划设置后，多成功了 1 次。摘要里的 20 个百分点还包含搜索设置的变化。样本很小，不能据此宣称编码器单独使抓取成功率稳定提高 20 个百分点。另一个容易混淆的结果来自[表 7 的地面机器人导航](https://arxiv.org/html/2603.14482v3#S3.T7)。作者另训练条件扩散 Transformer，评估开环轨迹。ViT-G 在 Tartan Drive 上归一化轨迹误差 ATE 为 5.687，平均规划用时为 10.6 秒。开环轨迹误差没有测量无人机在视觉反馈下能否持续纠正偏差。

## 获得源码、模型与权重

下面的代码入口固定到本次核验的 Git 提交。B、L、g、G 表示不同规模的 Vision Transformer，g 和 G 区分大小写。M 表示百万参数，B 表示十亿参数。规模按官方主干表近似计，额外的预测头、探针、语言模型另算。

| 选择 | 公开下载入口及用途 | 使用前需要核对 |
|---|---|---|
| I-JEPA | [官方权重表](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/README.md#pretrained-models)，含 IN1K 与 IN22K 的 ViT-H、ViT-g 配置，适合单图实验 | [仓库许可 CC BY-NC 4.0](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/LICENSE)，仓库已归档 |
| V-JEPA | [视频主干与探针](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/README.md#pretrained-models)，ViT-L、H，可分开复测动作识别 | [仓库许可 CC BY-NC 4.0](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/LICENSE) |
| V-JEPA 2 | [Meta 发布的 Hugging Face 模型集合](https://huggingface.co/collections/facebook/v-jepa-2-6841bad8413014e185b497a6)，L / H / g 约 300M / 600M / 1B，g 另有 384 版 | [L 模型卡标注 MIT](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)，注意每段帧数及分辨率 |
| V-JEPA 2-AC | [动作条件权重与配置](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md#pretrained-action-conditioned-backbone-via-pytorch-hub)，[能量曲面示例](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/notebooks/energy_landscape_example.ipynb) | 检查末端位姿、动作含义和时间对齐，机械臂动作与无人机速度不能直接互换 |
| V-JEPA 2.1 | [官方权重表](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md#v-jepa-21-pretrained-checkpoints)，384 输入，B / L 为蒸馏的 80M / 300M，g / G 为 1B / 2B | [加载函数](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/hub/backbones.py) 对蒸馏版和大模型读取不同的权重键，通用视觉权重还需要配合下游控制模块 |

[2 系列许可说明](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md#license) 将主要代码列为 MIT，并列出采用 Apache 2.0 的数据处理文件。各项权重、数据和第三方代码需要逐项核对条款。本仓库仅提供检索入口，没有随附这些上游权重或数据集。

### 最小加载示例

如果希望只读取 2.0 视频特征，可在独立环境中使用支持 V-JEPA 2 的 Transformers、PyTorch、Torchvision，参考 [Transformers 的 V-JEPA 2 文档](https://huggingface.co/docs/transformers/en/model_doc/vjepa2)。下面用全零帧测试输入约定，正式实验应换成按固定采样率提取的 RGB 帧，并记录模型修订号。首次运行会下载大模型。该片段按上游接口编写，本仓库的自动化测试不下载或运行这些权重。

```python
import torch
from transformers import AutoModel, AutoVideoProcessor

name = "facebook/vjepa2-vitl-fpc64-256"
processor = AutoVideoProcessor.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()
clip = torch.zeros((64, 3, 256, 256), dtype=torch.uint8)
inputs = processor(clip, return_tensors="pt")
with torch.inference_mode():
    tokens = model(**inputs).last_hidden_state
print(tokens.shape)  # batch, spatiotemporal positions, feature channels
```

模型把相邻两帧和 $16\times16$ 像素合成一个时空块。若处理后仍是 64 帧、256 像素，理论格点数为 $(64/2)(256/16)^2=8192$。把输出张量的第二维与这个数对照，比只看输出是否非空更容易发现采样和分块错误。上述代码只读编码结果，对零输入得到的特征值没有任务解释。

对于 2.1 或 2-AC，另行检出并审阅上述官方仓库，固定到 `204698b45b3712590f06245fbfba32d3be539812`。在已安装 PyTorch、`timm` 和 `einops` 等上游依赖的环境中，可从本地源码加载下列模型之一。

```python
import torch

# Set this path to a reviewed local checkout of facebookresearch/vjepa2.
source_dir = "./vjepa2"
entry = "vjepa2_1_vit_base_384"
# To study the robot action predictor instead, set entry = "vjepa2_ac_vit_giant".
encoder, predictor = torch.hub.load(source_dir, entry, source="local")
encoder.eval()
predictor.eval()
print(sum(p.numel() for p in encoder.parameters()))
```

这里 `source="local"` 控制加载哪份 Python 源文件，预训练权重仍会按上游代码下载。两种入口都返回两个模块，但预测器接受的条件不同。若要做离线审计，应预先保存权重、哈希及依赖版本。

## 如何把证据用在 RoomFlight

本仓库的[训练过程](../../learn.py) 将当前帧和后继帧在同一批中编码。训练用两维速度和 192 维特征预测后继特征，目标分支也接收梯度。部署时[飞行策略](../../fly.py) 直接输出横向控制量。它与上文共用特征预测思想，但没有沿用 Meta 的图块教师网络，也没有运行 2-AC 的候选轨迹搜索。

下一轮仿真有三个可以分别证伪的假设。

1. **编码器保留了门框位置。** 在完全未见的布局上冻结编码器，以同样容量的线性探针回归门框左右边缘和横向偏差。将亮度和门宽分开变化，若房间类别仍然正确但边缘误差变大，就有理由研究位置监督。
2. **预测器识别了动作后果。** 在同一仿真状态复制多个候选动作，比较真实动作、交换动作、复制当前特征三种预测。图像和历史固定，才有机会排除仅靠背景纹理猜未来的解释。应同时报告误差大小与动作排序。
3. **决策器利用了有效的预测。** 固定观测信息、规划时域、候选数、仿真延迟和底层控制器，比较直接动作头、相同搜索配简化运动学、相同搜索配学习预测器。只有第三组改善独立布局上的过门率，且延迟和碰撞成本可接受，才能声称学习到的未来表征增加了决策价值。
