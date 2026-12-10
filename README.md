# 智能人行道状态与违停监测 · 算法部分

面向四足机器人巡检平台的视觉算法：**地面缺陷检测** + **盲道区域分割** + **盲道违停判定**。
本仓库是 [Ultralytics](https://github.com/ultralytics/ultralytics) 的派生分支（基于 8.4.220），
六个结构/损失改进模块直接实现在包内，训练脚本放在仓库根目录。

> 仅覆盖深度学习与训练部分；机器人本体、导航、嵌入式部署不在本仓库范围内。

---

## 任务与模型

| 任务 | 数据 | 模型 | 输出 |
|---|---|---|---|
| 地面缺陷检测 | MRDD 砖砌子集（2,873 张，框标注） | YOLO11s + 六个改进模块 | 4 类缺陷框、类别、置信度 |
| 盲道区域分割 | TP-Dataset（1,386 张，像素掩码） | SegFormer-B1 | 二值盲道掩码 |
| 盲道违停判定 | 无训练数据（COCO 零样本） | BoT-SORT + 规则层 | 违停事件、遮挡率、证据帧 |

**缺陷类别**：`0 Pothole（坑槽）` `1 Abscission（剥落）` `2 Crack（裂缝）` `3 Undulation（起伏）`

### 改进模块

来自参考论文二（ASOC 2026），本仓库完成移植与工程化：

| 模块 | 位置 | 说明 |
|---|---|---|
| `AELA` | 检测头前 P3/P4/P5 | 通道 + 条带空间注意力，动态核尺寸 |
| `AMFA` | 主干末端、SPPF 之前 | 四路条带卷积 + 自门控多尺度融合 |
| `DHAF-AS` | 颈部 `C3k2` 原位替换（`C3k2DHAF`） | 分层通道拆分 + 可学习位移（ASF） |
| `SCDown` | 颈部下采样 | 上游已内置，本仓库直接使用 |
| `EMASlideLoss` | 分类损失 | 阈值附近样本加权，μ 用 EMA 自适应 |
| `NWD` | 框回归损失 | 高斯 Wasserstein 距离与 CIoU 混合 |

---

## 仓库结构

```
.
├── ultralytics/
│   ├── nn/modules/sidewalk.py        # AELA / AMFA / ASF / DHAF-AS / C3k2DHAF
│   ├── utils/sidewalk_loss.py        # NWD + EMASlideLoss
│   ├── utils/sidewalk_cli.py         # 配置 → 命令行参数的自动生成
│   ├── cfg/sidewalk/det.yaml         # 检测训练配置
│   ├── cfg/sidewalk/seg.yaml         # 分割训练配置
│   └── cfg/models/11/yolo11s-sw-*.yaml  # 五档消融模型
├── tools/gen_sw_yamls.py             # 上述 YAML 的生成脚本
├── train_det.py                      # 检测训练入口
├── train_seg.py                      # 分割训练入口
├── infer.py                          # 级联推理
├── datasets/mrdd.yaml                # 数据配置模板
└── RUN.md                            # 命令速查
```

对上游的改动只有三处：`nn/modules/__init__.py` 导出新模块、`nn/tasks.py` 导入并增加
`AELA/AMFA` 的通道推断分支和 `C3k2DHAF` 的注册，其余都是新增文件。

---

## 环境

```bash
conda create -n sidewalk python=3.10 -y && conda activate sidewalk
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install transformers timm
```

单张 24 GB 显卡（4090D）即可完成全部实验：检测约 15～20 小时，分割约 1 小时。

---

## 数据

```
<数据根目录>/
├── datasets/
│   ├── mrdd/                # images/{train,val,test} + labels/{train,val,test}
│   └── mrdd.yaml
└── TP-Dataset/              # JPEGImages / GroundTruth / Index
```

- **MRDD**：2,873 张砖砌路面，按近重复簇分组划分 7:2:1 → 2,011 / 575 / 287。
  两个视角（手机、无人机）在每个子集里比例一致，避免跨视角泄漏。
- **TP-Dataset**：1,391 张盲道图与二值掩码，9 段视频（Part01–Part09），其中 `Part06/1291` 缺图缺掩码，有效 1,390。

**两套划分**（`--opt index_dir=...` 切换）：

| 划分 | 目录 | train / val / test | 说明 |
|---|---|---|---|
| 帧级（原始） | `Index` | 824 / 281 / 286 | 随机划分；val 有 95.7%、test 88.5% 的帧与训练帧相距 ≤2 帧，存在邻帧泄漏 |
| 段级 | `Index/seg` | 764 / 226 / 209 | 按连续时间段划分，跨 split 最近间隔 13 帧，零重叠；保留 1,199 / 1,391 帧（86.2%），只在归属交界的 guard 处丢弃 |

段级划分由 `tools/make_seg_split.py` 生成（block 40 帧 + guard 12 帧，4:1:1 沿时间轴轮转，同归属的相邻块合并回收中间空档，帧数 <60 的 Part 整体进 train）：

```bash
python tools/make_seg_split.py --root datasets/TP-Dataset --out-dir Index/seg --dry-run  # 先看分配表
python tools/make_seg_split.py --root datasets/TP-Dataset --out-dir Index/seg
python tools/make_seg_split.py --layout thirds --dry-run   # 另一种布局：保留 91.4%，但 val/test 固定在每段尾部
```

代价是 train 比帧级划分少 60 帧（−7.3%），换来的是指标可比：论文里的精度应在 `Index/seg` 上报告，`Index` 的结果只能作为与早期实验的对照。

训练时用 `--data-path` 指定数据目录，仓库内的 `datasets/mrdd.yaml` 只是模板。

---

## 训练

### 检测

所有参数在 `ultralytics/cfg/sidewalk/det.yaml`，配置里的每个键都会自动生成同名命令行选项。

```bash
python train_det.py --print-cfg                        # 查看合并后的配置
python train_det.py --data-path /root/autodl-tmp/datasets/mrdd --name base
python train_det.py --epochs 100 --batch 32 --lr0 0.002  # 覆盖任意参数
python train_det.py --slide --nwd --nwd-ratio 0.3       # 开启两个损失
```

### 消融（八档）

```bash
D=/root/autodl-tmp/datasets/mrdd
python train_det.py --data-path $D --model yolo11s-sw-base.yaml --name p0_base
python train_det.py --data-path $D --model yolo11s-sw-aela.yaml --name p1_aela
python train_det.py --data-path $D --model yolo11s-sw-amfa.yaml --name p2_amfa
python train_det.py --data-path $D --model yolo11s-sw-dhaf.yaml --name p3_dhaf
python train_det.py --data-path $D --model yolo11s-sw-full.yaml --name p4_scdown
python train_det.py --data-path $D --model yolo11s-sw-full.yaml --name p5_slide   --slide
python train_det.py --data-path $D --model yolo11s-sw-full.yaml --name p6_nwd     --slide --nwd
python train_det.py --data-path $D --model yolo11s-sw-full.yaml --name p7_sampler --slide --nwd --class-weights
```

五档模型的结构差异：

| YAML | 内容 | 参数量 |
|---|---|---|
| `yolo11s-sw-base` | 基线 | 9,458,752 |
| `yolo11s-sw-aela` | +AELA | 9,471,305 (+0.13%) |
| `yolo11s-sw-amfa` | +AELA+AMFA | 10,060,105 (+6.36%) |
| `yolo11s-sw-dhaf` | +C3k2DHAF | 10,206,685 (+7.91%) |
| `yolo11s-sw-full` | +SCDown | 9,555,549 (+1.02%) |

SCDown 抵掉了前序模块的参数增量，最终只比基线多 1.02%。

### 分割

```bash
python train_seg.py --tp-dir /root/autodl-tmp/TP-Dataset --epochs 40 --batch 8
python train_seg.py --segformer nvidia/mit-b0 --batch 16   # 显存紧张时换 B0
python train_seg.py --opt index_dir=seg --out runs/seg/b1_512_seg   # 段级划分（正式结果用这个）
```

产物 `runs/seg/best.pth`、`best_metrics.json`。评价指标：mIoU、Dice、边界 F1、断条率。
测试集评估与失败画像：`tools/analyze_seg.py --ckpt ... --tp-dir ... --index-dir seg`。

---

## 推理

```bash
python infer.py \
  --det runs/det/p6_nwd/weights/best.pt \
  --seg runs/seg/best.pth \
  --source demo.jpg \
  --background bg.jpg     # 固定机位的无车背景图；不提供则只做缺陷检测
```

流程：检测缺陷 → 分割盲道 → 用掩码过滤车辆框 → BoT-SORT 串轨迹 → 遮挡率与停留时长判定。

---

## 实验结果

> 待填。每档结果在 `runs/det/<name>/results.csv`。

| 档位 | mAP@0.5 | mAP@0.5:0.95 | 参数量 | 单帧延迟 |
|---|---|---|---|---|
| p0_base | | | | |
| p1_aela | | | | |
| … | | | | |

---

## 已知限制

1. **注意力加权采样只完成了一半**：`--class-weights` 是类别频率加权，论文中的 EMA 难度项尚未接入训练循环。
2. `SidewalkDetectionLoss.get_assigned_targets_and_loss` 复制自 ultralytics 8.4.220，升级库后需重新核对。
3. 自定义模块导出 ONNX 前需先跑一次 `model.export()` 验证算子兼容性。
4. 路缘石损坏检测因缺乏可用公开数据未纳入；不涉及振动等非视觉模态。

---

## 参考

1. Luo J, et al. 面向智能人行道状态监测的四足机器人框架. *Automation in Construction*, 2026, 181: 106600.
2. Zhang H, et al. 轻量化多尺度网络与分割协同的盲道违停检测方法. *Applied Soft Computing*, 2026, 203: 115967.
3. Xie E, et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *NeurIPS*, 2021.
4. Wang M, et al. Multisource Road Defect Dataset Featuring Brick Pavement. *Automation in Construction*, 2026, 185: 106874.

---

## 许可

本仓库继承上游的 **AGPL-3.0** 许可。上游框架见 [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)，
其文档仍保留在 `docs/` 与 `README.zh-CN.md` 中。
