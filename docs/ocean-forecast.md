# 联合预报对照实验

## 数据

训练命令读取以下两套数据的本机或服务器路径。

| 数据 | 内容 |
| --- | --- |
| 八通道历史场 | 西北太平洋 0.25° 网格、三小时间隔，通道依次为表层流东向和北向分量、有效波高、浪向正弦和余弦、平均浪周期 VTM02、风东向和北向分量 |
| 分区浪历史 | 风浪、第一涌浪、第二涌浪，每组包含有效波高 VHM0、平均浪周期 VTM01 和浪向 VMDR |

`TRAINING` 指向已处理的训练目录，其中包含 `data_grid.npy`、`timestamps.npy`、`coords.npy`、`ocean_mask_2d.npy`、`norm_mean.npy`、`norm_std.npy`、`indices.npz` 和 `meta.json`。主数组维序为 `(时间, 纬度, 经度, 8)`。正式数据为 200×316，划分文件内的训练、验证、测试窗口数分别为 1,112、364、363。

`PARTITIONS` 指向 `partitions.npy`，维序为 `(时间, 纬度, 经度, 3 个分区, 3 个变量)`，保留 NetCDF 的整数编码。时间、网格和经纬度顺序需与八通道数据一致。

- 用 [训练切分脚本](../scripts/prepare_modelscope_ocean.py) 可从现成的三小时网格目录生成训练目录，传入 `--history 25 --leads 1 2 3 4 5 6 7 8 --issue-stride 3`。
- 如果手头是已有 `manifest.json` 的分区浪 NetCDF 目录，用 `python -m scripts.prepare_wave_partition_training partitions "$TRAINING" "$PARTITION_NETCDF" "$PARTITIONS"` 生成对齐文件。

正式实验使用过去 72 小时的 25 帧，一次预报未来 3、6、9、12、15、18、21、24 小时。每 9 小时起报一次，沿用已有窗口索引和训练集归一化参数。

## 多尺度 CTGNet

`multiscale-trajectory` 从头训练，沿用 25 帧历史、8 个预报时效和固定切分。隐藏宽度为 64，共 4 层，含 74,896 个可训练参数。模型保留原网格的状态与输出。区域分支在 4 倍和 16 倍尺度分别保留变量与时效索引。每次图更新融合原地、细尺度上游、中尺度和大尺度四条路径，并对风、流和总浪能量施加沿路径对齐的变化量损失。三个分区浪使用独立辅助监督。

从 [ModelScope 数据集](https://modelscope.cn/datasets/justimaginary/WNP-Wind-Wave-Current-3H) 下载数据。将 `TRAINING` 指向数据文件目录，将 `PARTITIONS` 指向其中的 `partitions.npy`。示例中的设备编号按运行环境设置。

```bash
TRAINING=/path/to/WNP-Wind-Wave-Current-3H
PARTITIONS="$TRAINING/partitions.npy"
OUT="$PWD/runs/ctgnet"
GPU_IDS=0,1

CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m scripts.train_ocean_correctors multiscale-trajectory "$TRAINING" "$PARTITIONS" "$OUT" \
  --epochs 40 --seed 42 --lr 0.0003 --workers 2 --checkpoint-steps --cuda-memory-gib 10
```

使用验证集 9 小时和 18 小时综合评分选优，输出保存在 `$OUT/multiscale-trajectory/`。单种子实验的最佳权重在第 37 轮。所用双卡配置每卡 PyTorch 峰值预留显存为 6.93 GiB。

以下为同一批 363 个测试窗口上的 9 小时 / 18 小时误差。

| 模型 | 波高 RMSE（m） | 浪向 MAE（°） | 浪周期 RMSE（s） | 风矢量 RMSE（m/s） | 流矢量 RMSE（m/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 多尺度 CTGNet | 0.195 / 0.298 | 6.70 / 11.27 | 0.433 / 0.601 | 2.498 / 3.319 | 0.0786 / 0.1102 |
| 上一版 CTGNet | 0.206 / 0.331 | 7.13 / 12.58 | 0.446 / 0.636 | 2.705 / 3.797 | 0.0833 / 0.1177 |
| attention＋DSLCast | 0.223 / 0.343 | 7.82 / 13.74 | 0.473 / 0.660 | 2.684 / 3.603 | 0.0792 / 0.1175 |

## 运行三组对照

`PNP_SOURCE` 指向单独下载的 [PnP-Corrector 作者仓库](https://github.com/Alexander-wu/PnP-Corrector)。正式对照使用提交 `70e63ba20a6a9d19addb792de73d7cccb9975e98` 中的 `correction_agent_more_spheres/networks/DSLCast_coupler.py`。修正器权重在本项目数据上训练。

在仓库根目录设置已有数据、上游代码目录和新运行目录。以下变量中的路径按本机实际情况填写。

```bash
TRAINING=/path/to/aligned-training
PARTITIONS=/path/to/partitions.npy
PNP_SOURCE=/path/to/PnP-Corrector
OUT="$PWD/runs/ocean-corrector-comparison"
```

可以先用 CPU 跑小样本，按 `attention → cache → response → pnp` 的顺序检查完整流程。

```bash
for stage in attention cache response pnp; do
  python -m scripts.train_ocean_correctors "$stage" "$TRAINING" "$PARTITIONS" \
    "$OUT-smoke" --pnp-source "$PNP_SOURCE" --device cpu --epochs 1 --limit 2 --workers 0 || break
done
```

正式实验在 Linux 上用 GPU 运行，先设置 `GPU_RESPONSE` 和 `GPU_PNP` 为获准使用的设备编号。两项传同一编号时顺序运行，传不同编号时两个修正器分别等各自的卡空闲再运行。

```bash
bash scripts/run_ocean_corrector_comparison.sh "$(command -v python)" \
  "$TRAINING" "$PARTITIONS" "$PNP_SOURCE" "$OUT" "$GPU_RESPONSE" "$GPU_PNP" \
  --seed 42 --epochs 40 --workers 2
```

主干完成后，脚本用验证集最佳权重生成三个划分的预报缓存。两个修正器读取相同缓存，训练和测试目录分别为 `attention/`、`response/` 和 `pnp/`。单组结果写入 `test_metrics.json`，最佳和最新训练权重分别为 `best.pth` 和 `last.pth`。以相同参数重启可从已保存的轮次继续。

## 全分辨率波浪图对照

独立图模型在 200×316 原网格上递推八步，使用上述数据划分。前四个阶段的隐藏宽度为 24，滚动历史和全历史版本均为 48。用 `python -m scripts.train_ocean_correctors <阶段> "$TRAINING" "$PARTITIONS" "$OUT"` 选择阶段。每个阶段有独立的结果和检查点目录，训练入口默认种子为 42。

| 阶段 | 波浪迁移 | 源汇 | 总浪向 |
| --- | --- | --- | --- |
| `coupled-graph` | 上游采样 | 原版衰减和加性能量补充 | 独立旋转 |
| `coupled-graph-source` | 上游采样 | 有界相对增长率、风浪生成与边界输入 | 独立旋转 |
| `coupled-graph-transport` | 从出发格点分配能量 | 同上 | 独立旋转 |
| `coupled-graph-direction` | 从出发格点分配能量 | 同上 | 迁移转角与源汇转角，附加圆周转角损失 |
| `coupled-graph-history` | 在候选边上分别引入风和流的门控分数 | 同上 | 同上 |
| `coupled-graph-full-history` | 全历史节点注意力，使用递推海流参与迁移 | 同上 | 同上 |

能量分配对每个出发格点归一化，同步分配分区能量、能量加权周期和浪向矢量矩。面积权重为纬度余弦，开放边界单独记流出份额。源汇读取迁移后的能量、净迁移量、周期和相对风况，每三小时的对数能量倍率限制在 ±0.25。风浪有局地种子项，涌浪在区域内衰减并可从开放边界带补入。

总浪向从有效的起报观测出发，迁移和源汇引起的转角由各自的浪向一致性与可学习门控加权，残差转角限于每步 ±10°。完整模型以权重 0.1 加入转角损失，只使用两个端点方向都有效的连续帧。

### 滚动历史版本

`coupled-graph-history` 在观测和递推阶段共用四帧编码器，输入原值、前缀均值、原地差分及掩码。沿路径迁移后的残差与编码结果共同更新每个节点的记忆。预测帧按所在位置加入可学习标记，海流分支额外读取间隔 12、24、48 小时的值和有效性。局地卷积和膨胀卷积保留全分辨率，只有跨区域注意力使用 16×16 海域分块。

训练时取末四对相邻历史观测，在合法候选边上比较波高、周期、浪向和按终点速度回推的距离。涌浪匹配允许换序。跳过弱浪、缺测和候选不足的格点，以匹配置信度加权 KL 散度，系数为 0.05。预报阶段只向窗口追加预测值。风浪与涌浪分别学习风和流对迁移边的门控，两组涌浪共享参数。

主损失按格点面积加权，风和流使用归一化矢量误差，波高、周期和浪向按 0.6、0.2、0.2 加权。浪向用单位圆弦长，其余误差等权混合绝对项与平方项。参考波高至少 4 m 的格点在波高损失中权重乘以 1.5。选优仍沿用 9、18 小时验证评分。

### 全历史与海流旋转

`coupled-graph-full-history` 对风、海流和三个分区浪的每个格点分别做因果时间注意力。每帧把原值、有效前缀均值、相邻差分、迁移残差、有效性、总浪信息与观测或预测标记编码为键和值。每次只为新帧生成查询，按可用性、相对时距和来源对全部已编码帧加权。25 帧观测产生 24 组相邻差分和迁移监督。预报时逐帧追加预测，第 8 步可读取全部 25 帧观测和前 7 帧预测。未来参考场只参与损失与评估。

海流保留上一时刻的矢量和三小时增量。增量经格点自适应旋转和缩放后，与空间迁移贡献、风应力和波浪驱动的局地增量相加。初始旋转项为 `(a·Δu + b·Δv, a·Δv − b·Δu)`，其中 `a=0.583812`、`b=0.699783` 来自本实验训练集每隔四个窗口抽取一次的 278 个窗口。相邻矢量有缺测时关闭该项。辅助损失以 0.1 权重监督增量幅度和方向，参考增量小于 0.01 m/s 时跳过方向项。原四帧版本仍使用独立的阶段名和检查点。

### 分区浪向与海流相位

`coupled-graph-phase` 读取 `coupled-graph-full-history` 的权重，固定主干和原图的迁移边。默认读取同一输出目录下的 `coupled-graph-full-history/best.pth`。也可用 `--history-checkpoint` 指定其他实验目录的 `best.pth` 或 `last.pth`。后者使用内嵌的验证最佳权重。训练入口核对阶段、运行标识、数据路径和时效，记录源权重的轮次。

每个时效读取两段历史。第一段固定为 25 帧观测，独立给出该时效的分区方向和海流参考。第二段包括同样的观测和已经完成的预测，按时间顺序增加到 32 帧。各节点用空间卷积编码邻域，用时效相关的注意力读取时间序列。未来观测仅参与损失计算。

- 三个分区的方向矩沿冻结的边传播，再分别学习转角，按圆周短弧融合历史参考。两组涌浪共享参数，监督时允许互换。主导权由能量占比、上一时刻权重和竞争得分共同决定，只用于合成总浪向。损失同时约束方向、分区占比和相邻时效的风浪占比变化。真实转向大于 30° 的格点在总浪向损失中加倍计权。
- 海流用相邻观测增量的点积和叉积估计局地旋转，在观测不足时向随纬度变化的先验靠拢。先把历史增量对齐至起报相位，再直接积分到目标时效。这个参考与基于上一时刻的局地更新门控融合，缺少有效起报流或连续观测时使用冻结主干的海流。
- 新方向和海流只写入新增分支的时间序列。波高、周期和两个风分量从冻结主干逐格复制。新版的海流与方向不会反向改变主干的波能迁移或风场。

### 双卡训练

双卡数据并行每卡每步读取一个完整窗口，有效批量为 2。验证集和测试集按窗口拆分，汇总加权误差后再计算指标，检查点由主进程写入。设置 `GPU_IDS` 为两张卡的编号或 CUDA UUID，并按可用显存指定每卡的 `PER_GPU_GIB`。

```bash
CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m scripts.train_ocean_correctors coupled-graph-history "$TRAINING" "$PARTITIONS" "$OUT" \
  --checkpoint-steps --cuda-memory-gib "$PER_GPU_GIB"
```

## 正式对照结果

每格为 9 小时 / 18 小时。三组都使用上述数据，修正器共用同一份冻结的主干权重。结果来自单个种子，以海洋有效格点按纬度面积加权。

| 模型 | 波高 RMSE（m） | 浪向 MAE（°） | 浪周期 RMSE（s） | 风矢量 RMSE（m/s） | 流矢量 RMSE（m/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原联合 attention | 0.270 / 0.440 | 8.53 / 15.98 | 0.5115 / 0.7449 | 3.100 / 4.334 | 0.08040 / 0.12095 |
| attention＋改进修正器 | 0.226 / 0.358 | 7.92 / 14.26 | 0.4732 / 0.6791 | 2.772 / 3.944 | **0.07849** / 0.11783 |
| attention＋DSLCast（PnP） | **0.223 / 0.343** | **7.82 / 13.74** | **0.4730 / 0.6597** | **2.684 / 3.603** | 0.07922 / **0.11750** |
