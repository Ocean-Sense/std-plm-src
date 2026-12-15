# 西北太平洋风浪流联合预报

多尺度 CTGNet 利用 25 帧风、浪、流和分区浪历史，一次预测西北太平洋未来 3–24 小时的八个时效。模型保留 0.25° 输出网格，使用原始、4 倍和 16 倍三种空间尺度建立跨变量和跨时效的传播路径。

当前模型用 74,896 个可训练参数。在同一批 363 个测试窗口上，相比 attention＋DSLCast，全时效综合评分由 0.3538 降至 0.3247，39/40 项时效与指标组合的误差更低。结果来自单次训练，具体配置和指标见[实验文档](docs/ocean-forecast.md)。

数据在 [ModelScope](https://modelscope.cn/datasets/justimaginary/WNP-Wind-Wave-Current-3H) 托管。使用训练入口的 `multiscale-trajectory` 阶段运行当前模型。

## 基线与修正器

三组对照共用原联合时空 attention 主干。主干从头训练后固定权重，两个修正器各自训练。

| 阶段 | 方法 |
| --- | --- |
| `attention` | 原联合 attention，加入风浪和两组涌浪的历史编码 |
| `response` | 我们的修正器，利用同一时效及更早时效的风场改变量修正浪和流 |
| `pnp` | [PnP-Corrector](https://proceedings.mlr.press/v306/wu26bo.html) 的 DSLCast，接入同一主干，逐时效修正 |

两个修正器都读取主干的八通道预报和四个起报时海况特征，并输出八通道预报。正式测试使用同一批 363 个窗口。18 小时波高 RMSE 依次为 **0.440、0.358、0.343 m**。

## 仓库入口

| 路径 | 用途 |
| --- | --- |
| [model/multiscale_trajectory.py](model/multiscale_trajectory.py) | 多尺度 CTGNet |
| [model/ocean_correctors.py](model/ocean_correctors.py) | 主干封装与两个修正器 |
| [scripts/train_ocean_correctors.py](scripts/train_ocean_correctors.py) | 分阶段训练、缓存和评估 |
| [scripts/run_ocean_corrector_comparison.sh](scripts/run_ocean_corrector_comparison.sh) | 在 Linux GPU 服务器上依次运行三组实验 |
| [docs/ocean-forecast.md](docs/ocean-forecast.md) | 数据目录、运行命令和正式对照指标 |

## 本地检查

联合预报入口依赖 NumPy、pandas 和 PyTorch。以下 CPU 测试使用合成数据。

```bash
python -m unittest discover -s tests -v
bash -n scripts/run_ocean_corrector_comparison.sh
```
