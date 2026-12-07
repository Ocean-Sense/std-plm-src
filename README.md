# 西北太平洋风浪流联合预报

项目利用风、浪、流历史场和分区浪历史，预报西北太平洋未来 3–24 小时的风、浪和表层流。三组正式对照共用同一个原联合时空 attention 主干。主干从头训练后固定权重，两个修正器各自训练。

| 阶段 | 方法 |
| --- | --- |
| `attention` | 原联合 attention，加入风浪和两组涌浪的历史编码 |
| `response` | 我们的修正器，利用同一时效及更早时效的风场改变量修正浪和流 |
| `pnp` | [PnP-Corrector](https://proceedings.mlr.press/v306/wu26bo.html) 的 DSLCast，接入同一主干，逐时效修正 |

两个修正器都读取主干的八通道预报和四个起报时海况特征，并输出八通道预报。正式测试使用同一批 363 个窗口。18 小时波高 RMSE 依次为 **0.440、0.358、0.343 m**。

## 仓库入口

| 路径 | 用途 |
| --- | --- |
| [model/ocean_correctors.py](model/ocean_correctors.py) | 主干封装与两个修正器 |
| [scripts/train_ocean_correctors.py](scripts/train_ocean_correctors.py) | 分阶段训练、缓存和评估 |
| [scripts/run_ocean_corrector_comparison.sh](scripts/run_ocean_corrector_comparison.sh) | 在 Linux GPU 服务器上依次运行三组实验 |
| [docs/ocean-forecast.md](docs/ocean-forecast.md) | 数据目录、运行命令和正式对照指标 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 分支、评审和实验记录约定 |

## 本地检查

使用团队已有的 Python 环境。联合预报入口依赖 NumPy、pandas 和 PyTorch。以下 CPU 测试使用合成数据。

```bash
python -m unittest discover -s tests -v
bash -n scripts/run_ocean_corrector_comparison.sh
```
