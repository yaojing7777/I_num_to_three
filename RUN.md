# 人行道检测 + 盲道分割 · 运行说明

本仓库是在 ultralytics 官方代码基础上的**个人分支**，所有改动都在包内，训练脚本放在仓库根目录。

## 对 ultralytics 的改动

| 文件 | 改动 |
|---|---|
| `ultralytics/nn/modules/sidewalk.py` | 新增 AELA / AMFA / ASF / DHAF-AS / C3k2DHAF |
| `ultralytics/nn/modules/__init__.py` | 导出上述模块 |
| `ultralytics/nn/tasks.py` | 导入模块；`parse_model` 增加 AELA/AMFA 的通道推断分支；`C3k2DHAF` 加入 base/repeat 集合 |
| `ultralytics/utils/sidewalk_loss.py` | 新增 NWD 与 EMASlideLoss |
| `ultralytics/cfg/models/11/yolo11s-sw-*.yaml` | 五档消融模型配置（由 `tools/gen_sw_yamls.py` 生成） |

## 模型配置

| YAML | 内容 | 参数量 |
|---|---|---|
| `yolo11s-sw-base.yaml` | 基线 | 9,458,752 |
| `yolo11s-sw-aela.yaml` | +AELA（检测头前三处） | 9,471,305 |
| `yolo11s-sw-amfa.yaml` | +AELA+AMFA（主干末端） | 10,060,105 |
| `yolo11s-sw-dhaf.yaml` | +C3k2DHAF（颈部原位替换） | 10,206,685 |
| `yolo11s-sw-full.yaml` | +SCDown（颈部下采样） | 9,555,549 |

SCDown 抵掉了前面的参数增量，最终只比基线多 1.02%。

## 环境

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e .          # 本仓库自身
pip install transformers timm
```

## 数据

```
/root/autodl-tmp/
├── datasets/mrdd/           # images/{train,val,test} + labels/{train,val,test}
├── datasets/mrdd.yaml
└── TP-Dataset/              # JPEGImages / GroundTruth / Index
```

仓库内的 `datasets/mrdd.yaml` 只是模板，训练时用 `--data-path` 指向真实位置：

```bash
python train_det.py --data-path /root/autodl-tmp/datasets/mrdd \
  --opt name=smoke --opt epochs=1 --opt batch=4 --opt imgsz=320
```

## 配置驱动

所有参数在 `ultralytics/cfg/sidewalk/det.yaml`。**配置里每个键都会自动生成一个同名命令行选项**，
`--opt key=value` 作为兜底（可传配置里没有的键）。

```bash
python train_det.py --print-cfg                 # 看合并后的完整配置
python train_det.py --epochs 100 --batch 32     # 直接覆盖
python train_det.py --slide --nwd --nwd-ratio 0.3
python train_det.py --no-val --no-plots         # 布尔取反
python train_det.py --slide false               # 或者这样写
python train_det.py --opt mixup=0.15            # 兜底写法，两者等价
```

优先级：YAML 默认值 < 专门的 `--flag` < `--opt`。键名拼错会报错并列出全部可用键。

## 消融

```bash
D=/root/autodl-tmp/datasets/mrdd
python train_det.py --opt model=yolo11s-sw-base.yaml --opt name=baseline   --data-path $D
python train_det.py --opt model=yolo11s-sw-aela.yaml --opt name=p1_aela    --data-path $D
python train_det.py --opt model=yolo11s-sw-amfa.yaml --opt name=p2_amfa    --data-path $D
python train_det.py --opt model=yolo11s-sw-dhaf.yaml --opt name=p3_dhaf    --data-path $D
python train_det.py --opt model=yolo11s-sw-full.yaml --opt name=p4_scdown  --data-path $D
python train_det.py --opt model=yolo11s-sw-full.yaml --opt name=p5_slide   --data-path $D --opt slide=true
python train_det.py --opt model=yolo11s-sw-full.yaml --opt name=p6_nwd     --data-path $D --opt slide=true --opt nwd=true
python train_det.py --opt model=yolo11s-sw-full.yaml --opt name=p7_sampler --data-path $D --opt slide=true --opt nwd=true --opt class_weights=true
```

每档结果在 `runs/det/<name>/`，合并配置存 `config.json`。

## 分割

配置在 `ultralytics/cfg/sidewalk/seg.yaml`，同样用 `--opt` 覆盖。

```bash
python train_seg.py --tp-dir /root/autodl-tmp/TP-Dataset --epochs 40 --batch 8 --name seg512
python train_seg.py --size 768 --batch 8 --name seg768
python train_seg.py --segformer nvidia/mit-b0 --batch 16 --name seg_b0
```

产物在 `runs/seg/<name>/`：`best.pth`、`best_metrics.json`、`config.json`。每次实验用不同 `--name`，不要共用目录。

## 推理

```bash
python infer.py --det runs/det/p6_nwd/weights/best.pt --seg runs/seg/best.pth \
  --source demo.jpg --background bg.jpg
```

## 已知限制

1. 注意力加权采样只实现"类别频率"部分（`--class-weights`），论文里的 EMA 难度项未接入。
2. `SidewalkDetectionLoss.get_assigned_targets_and_loss` 复制自 ultralytics 8.4.220，升级库后需重新核对。
3. 自定义模块导出 ONNX 前请先跑一次 `model.export()` 验证。
