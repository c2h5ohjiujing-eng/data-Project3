# 当代人工智能实验三：CIFAR-10 图像分类

姓名：李思彤　学号：10242150454

仓库地址：<https://github.com/c2h5ohjiujing-eng/data-Project3>

> 本项目以本地文件交付，由本人自行上传 GitHub。报告首部按上述地址排版；上传时请使用相同地址，具体见 `提交说明.md`。

## 内容与目录

从零训练基础 CNN 和改进 CNN，按验证准确率保存最佳模型，再在独立测试集计算总准确率、各类准确率、Macro-F1、混淆矩阵。改进 CNN 使用双卷积块、BatchNorm、Dropout、SE 通道注意力、随机裁剪和水平翻转。两组均使用 AdamW 和余弦学习率调度。

```text
main.py                 训练、评估、绘图、单图预测入口
models.py               BasicCNN、ImprovedCNN、SE
data.py                 固定分层划分、标准化、批量增强
engine.py               训练循环、最佳模型保存、指标计算
visualize.py            学习曲线、混淆矩阵、误分类图、Grad-CAM
tests/test_core.py      6项核心正确性测试
tools/prepare_mirror.py CIFAR-10镜像缓存准备与来源校验
tools/build_report.py   从实际结果构建5页PDF
tools/build_word.py     由相同正文与图表生成可编辑Word
tools/verify_results.py 提交前检查划分、预测、指标与PDF一致性
results/                划分索引、训练日志、模型权重、预测概率、图表
output/pdf/             实验三报告.pdf
output/word/            实验三报告.docx
```

## 环境与安装

Python 3.8 及以上。建议使用独立虚拟环境；本次实测环境和版本由 `results/*/train_summary.json` 自动记录。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

PyTorch 的 CPU/CUDA 版本请按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择。代码默认自动选择 CUDA；CPU 也能运行。原始实测使用 PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118、NumPy 1.24.3、Matplotlib 3.7.5，设备为 RTX 3050 Laptop GPU。

与本次实测一致的 PyTorch 安装示例（Python 3.8）：

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.24.3 matplotlib==3.7.5 Pillow==10.4.0
```

## 数据集与精确复现

CIFAR-10：官方训练集50,000张，测试集10,000张，32×32 RGB，10个类别。由于本机无法稳定下载多伦多官网，本次运行采用 `uoft-cs/cifar10` 的 Parquet 镜像，直接解码 PNG 像素，不缩放、不修改标签。

**本次训练集使用 Parquet 行顺序，与 torchvision 原始批次顺序不同。** 要复现报告结果，必须先准备同源镜像缓存，再执行训练命令。`results/data_metadata.json` 保存来源、源文件/像素/标签 SHA-256、数据规模和划分哈希。

```bash
python -m pip install pyarrow==17.0.0
python tools/prepare_mirror.py
```

默认从 `https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/plain_text` 下载。也可使用原始 Hugging Face 域名：

```bash
python tools/prepare_mirror.py --base-url https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text
```

如果已下载两个 Parquet 文件，将其命名为 `cifar10-train.parquet`、`cifar10-test.parquet`，然后运行：

```bash
python tools/prepare_mirror.py --parquet-dir path/to/parquet --output data
```

若不准备缓存，`main.py` 会回退到 torchvision 官方下载；这仍是有效的 CIFAR-10 实验，但由于训练集行序变化，同种子生成的划分不同，数值不应与本次报告逐项比较。

划分：种子 `20261207`，每类4,500张训练、500张验证，共45,000/5,000；测试集独立的10,000张不参与调参。划分保存为 `results/split_indices.npz`。训练和验证互斥、完整覆盖官方训练集。归一化均值 `(0.4914, 0.4822, 0.4465)`、标准差 `(0.2470, 0.2435, 0.2616)`。

## 训练、测试与绘图

在仓库根目录依次运行：

```bash
python main.py train --epochs 20 --batch-size 256 --lr 0.001 --seed 20261207
python main.py evaluate
python main.py plots
python tools/build_report.py
python tools/verify_results.py
python tools/build_word.py
```

`train` 仅使用训练集和验证集，不输出测试集指标。完成两组训练后再运行 `evaluate`，按验证集选出的 `best.pt` 计算测试指标。不要根据测试结果反复调参。

可选参数：

```bash
python main.py train --model improved --device cuda --epochs 20
python main.py train --model baseline --device cpu --epochs 20 --threads 4
python main.py train --model improved --epochs 50 --patience 10 --output results_custom
```

最后一条为独立探索示例，使用不同输出目录，不对应本次报告。默认关闭早停，严格按验证准确率提升保存模型；相同准确率保留更早权重。种子、确定性设置和版本会影响复现，跨平台不保证逐位一致。

## 已有模型与单图预测

本次实际结果（两组均训练20轮，全部10,000张官方测试图）：

| 指标 | 基础 CNN | 改进 CNN |
| --- | ---: | ---: |
| 最佳验证准确率 | 76.52%（第18轮） | 82.80%（第19轮） |
| 测试准确率 | 76.29% | 82.89% |
| 测试 Macro-F1 | 0.7632 | 0.8274 |
| 可训练参数 | 356,810 | 294,374 |
| 单次训练耗时 | 53.8秒 | 137.9秒 |

改进组测试准确率提升6.60个百分点。训练耗时为此次运行的记录，未重复测量，不作为严格的硬件性能基准。

`results/baseline/best.pt` 和 `results/improved/best.pt` 为实际训练所得权重。无需重新训练即可重算指标与图表，但仍需准备 CIFAR-10 数据。

```bash
python main.py predict --model improved --image path/to/image.png
```

输出前三个类别和 Softmax 分数。输入会转为 RGB 并缩放到32×32；任意外部图片可能存在域差异，分数并非已校准的正确概率。

## 指标、图表及解释

- `history.csv`：逐轮训练/验证 loss、accuracy、学习率和耗时。
- `train_summary.json`：最佳轮次、最佳验证准确率、参数量、环境、总训练耗时。
- `test_metrics.json`：总准确率、逐类召回率/精确率、Macro-F1、混淆矩阵。
- `predictions.npz`：全部10,000张测试图的标签、预测和10维概率。
- `figures/learning_curves.png`：两组 loss/accuracy 曲线。
- `figures/confusion_matrix.png`：改进模型测试混淆矩阵。行是真实标签，列是预测标签；数字是样本数，颜色是行归一化比例。
- `figures/misclassified.png`：高置信错误按不同“真实→预测”类别对去重后的前8张，非随机样本。
- `figures/grad_cam.png`：最后一个SE层输出的8×8 Grad-CAM，目标为预测类别原始logit；前两张为正确预测，后两张为误分类。

“每类准确率”定义为该类预测正确数/该类真实样本数，即召回率。测试集每类1,000张，因此宏平均类别准确率与总体准确率相同，Macro-F1不是同一指标。

训练准确率在训练模式下按各批次更新前预测累计；改进组开启随机增强及 Dropout。验证准确率在 eval 模式下计算，不能简单将两者差值解释为过拟合程度。

Grad-CAM 是局部响应线索，分辨率较粗，颜色按每张图独立归一化，不能证明因果关系。整体方案对比同时改变多个因素，未单独消融SE，也未进行多种子统计实验。

## 参考资料

1. [CIFAR-10 官方数据说明](https://www.cs.toronto.edu/~kriz/cifar.html)
2. [uoft-cs/cifar10 镜像源](https://huggingface.co/datasets/uoft-cs/cifar10)
3. Hu et al., Squeeze-and-Excitation Networks, CVPR 2018.
4. Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization, ICCV 2017.

数据集不放入 Git 仓库。提交包包含代码、README、结果、较小的模型权重和PDF，不包含本机运行库、下载缓存或虚拟环境。
