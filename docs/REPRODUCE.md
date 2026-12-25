# RoomFlight 复现与开发指南

[项目入口](../README.md) · [研究报告](REPORT.md) · [多步预测公式及表格](chapters/06-roomflight.md)

在仓库根目录运行以下命令。推荐 Python 3.10。下载依赖后，运行不需要网络服务或真机。所有代码只控制本地仿真。

## 从零安装

Windows PowerShell 下先创建独立环境。

```powershell
uv venv .venv --python 3.10
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
uv pip install --python $py -r requirements.txt
uv pip install --python $py torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py verify.py
& $py -m unittest -v test_physics test_project
& $py stats.py matched
```

Linux 下使用相同的 Python 小版本和 CPU 包，执行下面的安装与自检。只使用图像的程序不依赖显示服务器或 Windows 语音。

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python verify.py
python -m unittest -v test_physics test_project
python stats.py matched
```

若只想复核统计，安装 NumPy 2.2.6 即可。运行统计时不要加 `-O`，统计程序使用断言检查配对。缺少中文语音包时可使用直接指定意图模式。未验证 macOS。命令行输出含中文，终端乱码时可将 PYTHONUTF8 环境变量设为 1。

## 复跑两份可用权重

以下命令采用已激活的虚拟环境。PowerShell 中也可将 `python` 替换成 `& $py`。

```bash
python rerun.py --first 2 --strict
python rerun.py --strict
python fly.py --intent lit --condition shift --layout 3 --compare matched/bc-11.pt --output runs/compare.html
python fly.py --intent dark --left-lit --layout 17 --output runs/left.html
python forecast.py
```

- 两个策略乘两个场景各 192 次，另有 JEPA 固定意图 192 次，总共 960 次。从起点重新计算。第 3 号暗门对照预期 JEPA 碰撞、BC 成功。
- `rerun.py` 固定先生成 48 个布局再切片。直接把生成器参数 48 改为 2 会改变列抽样结果。`--strict` 对结局变化返回非零状态，终点误差仍需单独检查。输出默认为 runs/seed11/，详见 [此次 CPU 摘要](../studies/seed11/comparison.json)。
- `forecast.py` 默认 128 个布局。模型只看初始图像，同一动作递推三步。每行对应一个布局、曝光、横移速度和步数下的左右动作对。默认结果在 runs/forecast/，与 [参考表](../studies/forecast/results.json) 比较时应允许浮点误差。如果换权重，确认辅助头确实受过训练。BC 的辅助头不能作为训练完成的预测器。
- 无 `--intent` 时默认调用 Windows 离线识别。只有手动要求 `--mic` 时才打开麦克风。`--wav` 会把输入录音嵌入生成的网页，请勿将个人录音或回放提交到 Git。

## 在 CPU 上检查一次训练

```bash
python learn.py --device cpu --n 2 --batch 32 --epochs 1 --seeds 11 --modes jepa --folder runs/smoke
python fly.py --evaluate --folder runs/smoke --seeds 11 --methods jepa --count 2
```

这里一共 96 个训练对、3 次更新，训练得到的模型不用于评价方法优劣。只要数据、反向传播、保存、加载和闭环均能运行即可。批量至少 2，且应整除 48 倍布局数。默认训练仍为原 CUDA BF16 配置。完整复现实验要重训 15 个模型，见 [README](../README.md)。部分方法或少数种子测完后不能直接用完整统计脚本。每批实验请单独指定 `--folder` 或 `--output`，复用相同运行目录会替换其中同名结果。

## 数据契约

| 文件 | 行键与含义 | 使用限制 |
|---|---|---|
| [episodes.csv](../matched/episodes.csv) | condition、method、seed、layout、left_lit、goal | id 与 shift 的布局编号不能跨场景当作同一个房间，mask 复用 id |
| [probe.csv](../matched/probe.csv) | method、seed、layout | 相同画面，运动学只演化 0.4 秒，左右两种假想运动组成一对 |
| [stress-11.csv](../matched/stress-11.csv) 等 | 与主实验相同的键，三份种子表 | 同一组 24 个几何布局上改变门宽与曝光，属事后检验 |
| [pairs.csv](../studies/forecast/pairs.csv) | exposure、speed、steps、layout | 重复使用 128 个布局，单种子，布局号只在本表内有效 |
| [训练日志示例](../matched/jepa-11.json) | loss_history 每轮依次为动作、预测和正则损失 | 记录未乘权重的分量。没有计入总损失的分量也会计算 |

距离用米，时间用秒。x 横向向右为正，y 向前为正，门墙在 y=0。left_lit 为 1 表示左房间亮灯。goal 可为 lit 或 dark。reason 可为 success、collision、wrong、timeout。每条记录只记一个终局。直接传意图的评估不包含语音错误。

## 修改与发布

先运行单元测试和回放，再将要发布的路径逐项暂存。更新报告需要 Pandoc 3.11，运行以下命令。报告构建器不下载论文，不访问远端。增减引文时同步更新 [papers.json](papers.json)，日期以英文日、月、年排列。

```bash
python tools/build_report.py
git add docs
python tools/manifest.py
git add SHA256.txt
python verify.py
git diff --cached --check
```

清单脚本枚举 Git 索引中的路径，读取本地内容计算 SHA-256。请先核对暂存文件与工作区相同。清单只检测传输和编辑误差。可信版本还需核对提交来源。GitHub 自动检查使用 Linux CPU，覆盖主记录、单测、部分飞行、极小训练和预测流程。Windows 的音频检查另行运行 `.\run.ps1 -Mode Check`。

## 项目边界与来源

模型是双门合成任务上的实验权重。仿真通过率不能当作真机安全性或商业演示的复现率。第三方 SIGReg 源码随附[原始许可](../LICENSE-le-wm.txt)。依赖和外链模型分别遵循各自许可。本次发布未给项目自有部分另行指定开源许可证。
