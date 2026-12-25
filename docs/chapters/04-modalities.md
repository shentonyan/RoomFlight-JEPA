# 04　从语音到三维空间，JEPA 究竟在预测什么

给 RoomFlight 一段“飞进亮灯的房间”的录音，可以问四个不同的问题。它说了什么？画面中哪扇门亮着？说话者指定了哪扇门？照眼前的速度飞过去会不会碰门框？四个问题需要的监督信号各不相同。**判断一个模型能不能接手某个环节，先看它在训练时预测的目标，再看测试时给了它哪些信息。**

[本项目的实验说明](../../README.md)和[策略实现](../../learn.py)给出了一个具体的分界。离线语法识别器输出一个二元意图，神经网络从画面计算两个横向速度，再按意图选择其中之一。所有批量闭环试验都直接获得正确意图。下文的文献数据来自作者论文、代码或模型卡，社区实验另标，均未计入本项目的飞行结果。编号按问题组织，年份取首个公开版本或注明的会议年份。

## 1　先区分三种跨模态任务

| 训练信号 | 例子 | 必须追问的评测条件 |
|---|---|---|
| 在同一种输入中补全被遮挡区域 | [Speech-JEPA](https://github.com/labhamlet/SpeechJEPA) 把局部波形特征映射到教师网络的完整上下文特征 | 要识别文字，还需多少标注和什么解码器？ |
| 从一种观测预测同一事件的另一种表述 | [VL-JEPA](https://arxiv.org/abs/2512.10942) 从画面和问题预测答案的嵌入 | 给了备选答案吗？能处理没有正确候选项的情况吗？ |
| 从现在与动作预测之后的状态 | [RoomFlight 的辅助预测头](../../learn.py) 使用当前特征和两维速度 | 预测头是否参与在线选动作？复制当前特征能做到多好？ |

[Baevski 等的 data2vec，ICML 2022](https://proceedings.mlr.press/v162/baevski22a.html) 已在语音、图像和文本上用局部输入预测完整输入的上下文化表示。这是理解 JEPA 的重要前序工作。三种模态采用相近的算法，与三种模态共用一个已经对齐的坐标系，属于两种强度不同的主张。即使两套编码器分别做出了很好的分类，在它们的输出之间直接计算余弦相似度也可能毫无意义。

## 2　视觉与语言，预测答案的意义需要多少钱

### VL-JEPA 的输入、训练和推理

[Chen 等，VL-JEPA，2025 年 12 月首发，2026 年 2 月修订版第 2–3 节](https://arxiv.org/pdf/2512.10942v2) 把任务写成从视觉输入 $v$ 与问题 $q$ 预测目标文本 $y$ 的表示。默认视觉端冻结 304M 参数的 V-JEPA 2 ViT-L。预测器用 Llama-3.2-1B 最后八层初始化，关闭因果掩码，让问题和视觉特征双向注意。输出对非填充位置平均池化。目标侧从 EmbeddingGemma-300M 初始化，两个分支投影到 1,536 维。训练先处理无问题的图文和视频描述，再引入问答等有监督样本。论文报告预训练用 24 个节点、每节点 8 张 H200，历时四周。这个预算包括大规模跨模态训练，无法据此推算一个二分类口令识别头的成本。

令 $p_i$ 为第 $i$ 个预测、$t_i$ 为对应文本向量，两者均作单位长度归一化。按[论文第 2 节](https://arxiv.org/pdf/2512.10942v2#page=3)的双向 InfoNCE 写出单批次的简化目标，$\tau>0$ 是温度，$B$ 是批量大小。

$$
s_{ij}=\frac{p_i^\top t_j}{\tau},\qquad
L=-\frac{1}{2B}\sum_{i=1}^{B}
\left[
\log\frac{\exp(s_{ii})}{\sum_j\exp(s_{ij})}
+\log\frac{\exp(s_{ii})}{\sum_j\exp(s_{ji})}
\right].
$$

推理时只需区分有限答案，就可以对候选文本向量 $e_k$ 取 $\arg\max_k p^\top e_k$。需要自然语言输出时，再用解码器生成文本。辨认固定候选、自由生成和直接输出控制量应分别评价。

### 三个容易读错的数字

| 论文实验 | 原始结果 | 适用边界 |
|---|---|---|
| [第 4.5 节，嵌入预测与逐词生成](https://arxiv.org/pdf/2512.10942v2#page=7) | 看过 1,500 万样本时，三个视频描述集平均 CIDEr 为 14.8 对 7.1，三个视频分类集平均 top-5 准确率为 41.0% 对 27.2% | 这组对照换用了共同冻结的 Perception Encoder ViT-L/14，预测器约 0.5B，对照语言模型约 1B。数据和训练日程对齐，但参数量有别 |
| [表 3，WorldPrediction-WM](https://arxiv.org/pdf/2512.10942v2#page=6) | 基础版 63.9%，监督微调版 65.7% | 已给初态和终态，在四段候选视频中寻找原因。能看见终态是关键，飞行前预测碰撞没有这个条件 |
| [图 4，EgoExo4D 选择性解码](https://arxiv.org/pdf/2512.10942v2#page=8) | 按嵌入变化选择约 0.35 次/秒，接近每秒一次均匀解码的描述得分 | 约 2.85 倍描述解码频次差。视觉计算仍在进行，不能当作端到端延迟或飞控周期改善 2.85 倍 |

可查的[社区实现 Open-VLJEPA](https://github.com/dion-jy/open-vljepa)和[对应检查点](https://huggingface.co/cun-bjy/open-vljepa)提供了较小规模的复现实例。模型卡报告的是 **MSRVTT 域内训练、500 个视频候选、文本检索视频 R@1 为 23.90%**。`best.pt` 只含部分模块，冻结的视觉端需另取。这个检查点不能充作 Chen 等人的原始全量权重。它也提醒我们，检索结果至少应附候选池大小、查询方向和是否同域训练。

### LeVLJEPA 与 U-JEPA 的两种做法

[LeVLJEPA 论文](https://arxiv.org/abs/2607.00784)和[作者代码及实验表](https://github.com/MLO-lab/LeVLJEPA)使用两个多层感知机，在图像和文本向量间双向预测，两侧目标均停止梯度。每个模态分别受 SIGReg 分布正则化约束。若 $R$ 代表 SIGReg，作者实现的权重组合为

$$
L=(1-\lambda_v-\lambda_t)L_{\mathrm{pred}}
  +\lambda_v R(Z_v)+\lambda_t R(Z_t).
$$

[公开 ViT-B/16 与文本权重](https://huggingface.co/lukaskuhn/LeVLJEPA-ViT-B-DataComp-200k)附有两个 safetensors 文件，模型卡标注 CC BY-NC 4.0。20 万步乘批量 4,096 等于约 8.19 亿次样本呈现，模型卡列出的可用图文对约 9,200 万。重复呈现次数和不同样本数相差很大。

[相同仓库的对照实验](https://github.com/MLO-lab/LeVLJEPA#results)中，冻结图像块特征、仅训练线性分割头时，ADE20K 的平均交并比（mIoU）为 23.15，InfoNCE 为 20.90。ImageNet 零样本分类 top-1 却为 42.45%，低于 InfoNCE 的 47.32%。选门依赖局部边缘和灯光，值得试验稠密特征的可用性，不能直接用全图分类得分选模型。

[U-JEPA，2026 年 12 月修订的预印本](https://arxiv.org/abs/2611.41048)保留指数移动平均（EMA）教师。图像上下文预测文本第 $j$ 个位置，目标是教师文本向量加教师图像向量的均值，反方向同理。

$$
z_{B\leftarrow A,j}=\tilde x_{B,j}+
\frac{1}{N_A}\sum_{i=1}^{N_A}\tilde x_{A,i}.
$$

作者对双向位置预测使用平滑 L1 损失。[原文表 1 和公式 3–5](https://arxiv.org/pdf/2611.41048#page=4)显示，CC12M 预训练下，MS-COCO 图搜文 R@1 从 CLIP 的 32.76% 提高到 U-JEPA 均值池化版的 37.56%。换成文搜图，同一模型的 23.89% 又低于 OpenCLIP 的 26.86%。**交换查询方向就足以改变相对排序。**

## 3　语言中有多个正确答案怎么办

[LLM-JEPA 论文公式 2](https://arxiv.org/pdf/2509.14252v2#page=3)从同一知识的两个表达开始，例如自然语言指令 $x$ 和对应程序 $y$。它保留下一词元预测损失，在其上增加两种表达之间的表示预测。以下用余弦距离表示后一项。

$$
L=L_{\mathrm{token}}+\lambda
\left(1-\cos\left(P(E(x)),E(y)\right)\right).
$$

[作者实现](https://github.com/galilai-group/llm-jepa)可切换距离、预测方向和辅助项采样比例。论文采用最后一层最后位置的表示，可以附加若干预测标记以复用语言模型的参数。两段文本在联合编码时通过注意力掩码相互隔离。若预测端看见答案，低损失就失去了验证跨表达预测的作用。

[论文表 2](https://arxiv.org/pdf/2509.14252v2#page=6)中，使用 Llama-3.2-1B-Instruct 架构随机初始化，在 NL-RX-SYNTH 训练五次，常规目标准确率为 $54.38\pm1.70\%$，附加预测为 $60.59\pm1.01\%$。这里有个值得保留的限定，作者发现模型难以学会停止生成，因而只要求输出**以标准答案开头**。完整字符串完全匹配会是另一个问题。

[社区项目 alrahit/LLM-JEPA](https://github.com/alrahit/LLM-JEPA#results-summary)把正则表达式生成和算术分别检查。其常规组与 $\lambda=1$ 组在合成正则表达式数据上分别为 38.35% 和 43.10%，在 GSM8K 上分别为 35.41% 和 34.65%。这是社区自报的另一套训练结果，缺少据此判定微小差异的重复试验证据。它可以提醒我们同时看对齐指标与最终任务成功率。

[The JEPA Paradox in Language](https://arxiv.org/abs/2607.23531)研究了确定性平方误差目标在多种合理补全文本下的退化。用一个简单例子即可说明机制。假设给定上下文 $x$ 后，下一个表征 $Y$ 等概率取单位向量 $u$ 或 $-u$。对任意预测 $p$，

$$
\mathbb E[\|p-Y\|^2\mid x]
=\tfrac12\|p-u\|^2+\tfrac12\|p+u\|^2
=\|p\|^2+1.
$$

最优解 $p=0$，却没有一个候选答案的表征为零。这个构造描述给定条件下的多解问题，与所有输入都输出常数的全局坍塌有区别。它针对平方误差，不能直接套到上面的双向 InfoNCE 或保留词元生成的 LLM-JEPA。

[Proving and Improving the Platonic Representation Hypothesis with JEPAs 的定理 1、命题 1](https://arxiv.org/pdf/2610.39302#page=3)给出另一个角度。有限世界状态经各模态单射观测，各模态共享正样本对分布，且总体目标的最优解在正交变换意义下唯一时，各编码器可恢复相差正交变换的表示。作者在白化、平方损失和谱隙条件下证明了相应唯一性，明确保留了完整 SIGReg 分布约束下的唯一性假设。RoomFlight 的同一句“亮灯”可对应不同门位和宽度，语音观测本身不具备这种单射性。

## 4　声音、语音和视听联合学习

**识别声音类别、转录词句、理解指令和按指令执行**需要分别测试。以下工作中有两个名称很相似的频谱模型。

- [A-JEPA，2023](https://arxiv.org/abs/2311.15830)把随机块遮挡逐步变成对时间和频率结构敏感的遮挡，用完整频谱上的 EMA 教师提供目标。该页另有 arXiv 管理员关于文本重叠的备注，引用方法时应保留这一出处信息。
- [Audio-JEPA，ICME 2025 论文表 II、III](https://arxiv.org/pdf/2507.02915#page=4)与[作者代码](https://github.com/LudovicTuncay/Audio-JEPA)采用 32 kHz、10 秒音频，形成 128 个 Mel 频带、256 个时间格的频谱图，训练中随机遮掉 40% 至 60% 的块。预训练数据约 5,338 小时。X-ARES 线性探针中，Speech Commands V1 任务得分为 0.152，同表 wav2vec 2.0 和 data2vec 为 0.714 和 0.927。换到 ESC-50 的近邻评估，三者得分依次为 0.140、0.081 和 0.040。评估对象和读出方式都在变，不能用这两行分数归因于某一个因素。
- [Speech-JEPA 训练代码](https://github.com/labhamlet/SpeechJEPA)和[基础权重](https://huggingface.co/labhamlet/speech-jepa-base)提供另一条路线。89.7M 参数，16 kHz 波形经卷积得到 20 毫秒一帧的特征，教师取顶端八层的归一化聚合。基础版只有表示，另有[加入连接时序分类（CTC）的 100 小时微调版](https://huggingface.co/labhamlet/speech-jepa-base-asr-100h)。该系列使用 LibriSpeech 英语数据。仓库预训练表列 370k 次更新，模型卡列 375k，做精确复现实验前应核对具体检查点的步号。模型卡加载例会执行仓库中的自定义代码，复用时宜先审阅并固定版本。
- [GLaS-JEPA 预印本](https://arxiv.org/abs/2609.37798)用当前编码器产生监督目标，以 SIGReg 约束分布，省去独立 EMA 教师。作者报告 57M 参数、960 小时 LibriSpeech 预训练，在冻结编码器的 SUPERB 自动语音识别任务得到 6.89% 词错误率（WER）。词错误率衡量转录编辑错误，无法据此估计中文“开灯”和“关灯”互相误判的概率。

### 两路输入应该保留多少共同信息

[MJEPA](https://arxiv.org/abs/2606.25225)使用统一的视听编码器，分别预测同模态与异模态特征。其消融中，移除跨模态预测后，共享编码器落后于独立单模态基线。[AV-JEPA](https://arxiv.org/abs/2607.15295)采用早期融合、整模态随机丢弃和 SIGReg，作者报告 VGGSound top-1 为 57.1%，AudioSet 平均精度均值（mAP）为 32.7。另一个分支 [JELAR](https://arxiv.org/abs/2609.34407)把冻结的波形表示用于音频问答模型的训练监督，生成文字前先预测中间向量。三者分别考察特征迁移、视听分类和问题回答。

[MM-LeJEPA 图 2](https://arxiv.org/pdf/2610.24681#page=3)把模态间的相关程度作为一个显式参数。令音频和视频表示都为 $d$ 维，其目标联合协方差写成

$$
\Sigma_\rho=\begin{pmatrix}
I_d&\rho I_d\\
\rho I_d&I_d
\end{pmatrix}.
$$

边缘协方差仍是单位阵。将对应坐标的和与差分别除以 $\sqrt{2(1+\rho)}$ 和 $\sqrt{2(1-\rho)}$，当 $|\rho|<1$ 时得到白化坐标。可直接展开方差验证。两路的和反映共享部分，差保留模态各自的信息。若把 $\rho$ 取到接近 1，差向噪声也会被放大。这是所选变换的代数性质，实际收益需要在真实配对数据上检验。

对于 RoomFlight，一条指令和一张画面的关系比两路同步录制的事件更特殊。同一张画面完全可以搭配两个相反目标。强迫画面向量只靠自己“预测用户要哪扇门”会制造不可解的监督冲突。更合理的输入是画面加口令，目标可以是目标门所在侧、门中心投影或后续状态。必须防止把仅训练时可用的目标坐标喂给控制器。

## 5　时间、点云、图和科学观测

| 工作及入口 | 目标如何构造 | 证据和边界 |
|---|---|---|
| [TS-JEPA 论文](https://arxiv.org/pdf/2509.25449#page=4) · [代码](https://github.com/Sennadir/TS_JEPA) | 一维卷积将时间序列分成不重叠片段，Transformer 从可见片段预测被遮挡片段的 EMA 表示，使用 L1 损失 | 冻结编码器后训练小预测头。表 2 的短期均方误差，ETT-Small 上 JEPA 为 0.017，自回归为 0.009。Weather 上为 0.015 和 0.022。短期误差与多步累积误差应分开看 |
| [Point-JEPA](https://arxiv.org/abs/2404.16432) · [代码和分任务权重](https://github.com/Ayumu-J-S/Point-JEPA) | 基于空间邻近性对局部三维点集贪心排序，使连续遮挡对应成块空间 | ShapeNet 预训练后，ModelNet40 线性支持向量机分类为 $93.7\pm0.2\%$。仓库注明发布权重挑自十次独立运行中的最佳结果。物体分类标签没有要求预测可通行距离 |
| [NodeJEPA](https://arxiv.org/abs/2608.04381) · [代码及坍塌检查脚本](https://github.com/OliverZ-dot/Node-Jepa) | 遮掉以节点为中心的多跳邻域，以谱特征和中心性作为预测条件 | 任务是节点分类。若迁移到在线观测，须检查构图和谱特征是否提前使用未来边 |
| [AnySat](https://arxiv.org/abs/2412.14123) · [项目页](https://gastruc.github.io/anysat) · [训练和模型入口](https://github.com/gastruc/AnySat) | 适配不同分辨率的空间编码器和多模态融合，在 GeoPlex 的 5 个数据集、11 种传感器上学习 | 覆盖地物制图、变化检测等。比较空间特征时需对齐真实覆盖范围，时间序列还要传入观测日期 |
| [EEG-JEPA](https://arxiv.org/abs/2608.00114) · [作者代码](https://github.com/SWF-hao/EEG-JEPA-official) | 按电极拓扑和时间尺度遮挡，分别设计目标内容、支持区域与层深 | 作者报告同骨干、同语料和时长下，冻结表示的 14 任务宏平均平衡准确率从波形重构的 40.49% 提高到 50.42%。该基准不能替代独立临床验证 |
| [JetParticle-JEPA](https://arxiv.org/abs/2606.14813) | 通过 Particle Transformer 预测被遮挡粒子在连续点集中的表示 | JetClass 等标签任务用来评价预训练，另考察探测器信息缺失。标签表现无法单独证明学到了可外推的动力学规律 |

这些例子中的“相邻”可以指时间连续、三维位置相近、图上跳数少，或者电极在空间上邻近。选遮挡方式就是在规定什么信息可以作为线索。尤其需要检查双向补全时可见的未来观测，在实时部署时是否存在。

## 6　一个可以在本机运行的反例

双向 InfoNCE 把同批次的非对应位置当作负例。如果四组样本在语义上只有“亮”和“暗”两种文本，每个类别有两个完全相同的答案，那么即使视觉判断完美，指定唯一配对索引仍然有歧义。以下只用 PyTorch 张量，不下载权重，不修改项目数据。

```python
import math
import torch
import torch.nn.functional as F

labels = torch.tensor([0, 0, 1, 1])
answers = torch.eye(2)[labels]
pred = answers.clone()                       # 假设语义已经判对
scores = F.normalize(pred) @ F.normalize(answers).T / 0.05
idx = torch.arange(len(labels))
single = (F.cross_entropy(scores, idx)
          + F.cross_entropy(scores.T, idx)) / 2
positive = labels[:, None] == labels[None, :]

def positive_set_loss(s, mask):
    log_all = torch.logsumexp(s, dim=1)
    log_ok = torch.logsumexp(s.masked_fill(~mask, -torch.inf), dim=1)
    return (log_all - log_ok).mean()

multi = (positive_set_loss(scores, positive)
         + positive_set_loss(scores.T, positive.T)) / 2
print(round(single.item(), 4), round(multi.item(), 4))
assert abs(single.item() - math.log(2)) < 1e-5
assert abs(multi.item()) < 1e-5
```

输出为 `0.6931 0.0`，前者接近 $\log 2$。第二个损失允许任一同义答案，占总概率的同义答案质量接近 1。这是一个人工构造的目标函数检验，与飞行成功率相互独立。当任务涉及“左侧亮门”和“右侧亮门”时，若答案包含方向，两句就不再同义，正例集合应随任务改变。

[当前实验](../../README.md)把口令识别和控制分开，后续可以固定同一批布局，先用正确意图，再用离线识别意图，最后换成候选语言模型的意图。按说话人划分声音测试集，按布局划分视觉测试集，同时记录口令拒识、亮暗混淆、错门、碰撞与到达。只有把这些误差分开，才能看清哪一段值得增加模型复杂度。
