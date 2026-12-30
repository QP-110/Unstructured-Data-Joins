# Unstructured-Data-Joins

浙江大学硕士学位论文《基于空间校准与统计风险路由的非结构化数据连接方法研究》的实验代码、结果摘要与论文存档。

## 阅读入口

- [阅读论文（PDF）](thesis/thesis.pdf) · [源码与编译](thesis/README.md)
- [数据来源与目录约定](spatial_join_v2_kit/data/README.md)
- [空间校准与路由实现](spatial_join_v2_kit/spatial_join_v3/) · [基础模块](spatial_join_v2_kit/spatial_join_v2/) · [测试](spatial_join_v2_kit/tests/)
- [五分片主实验](spatial_join_v2_kit/experiments/run_v3_five_split.py) · [V3 部分汇总](spatial_join_v2_kit/results_v3/)

阅读版包含中英文摘要、目录、七章正文与参考文献，省略签字页、致谢和个人简历。

## 论文实验索引

下表路径相对 `spatial_join_v2_kit/`。可直接查看汇总，无需下载数据、启动训练或使用 API。

| 内容 | experiments/ 下的入口 | 结果 |
|---|---|---|
| Pet 五分片单因素消融 | `run_v4_five_split_ablation.py` | [召回与漂移](spatial_join_v2_kit/results_v4/pet_five_split_ablation_summary.json) |
| 假负例噪声 | `run_v4_pn_noise_ablation.py` | [配对检验](spatial_join_v2_kit/results_v4/pn_noise_ablation_summary.json) |
| CUB-200 泛化及留类 | `run_v4_cub200_eval.py` | [消融与检索](spatial_join_v2_kit/results_v4/cub200_summary.json) |
| 总体分母级联、簇级 EB 与微观 LTT | `run_v4_routing_baselines.py` | [路由对比](spatial_join_v2_kit/results_v4/routing_baselines_summary.json) |
| Pet 两段漂移流 | `run_v4_aci_drift.py` | [ACI 对比](spatial_join_v2_kit/results_v4/aci_drift_summary.json) |

## 使用范围

建议在独立 Python 环境中从仓库根目录执行 `python -m pip install -r requirements.txt`。依赖清单未锁定具体版本，GPU 实验需另行匹配 PyTorch 和 CUDA。论文图件可用 `python spatial_join_v2_kit/experiments/check_thesis_figures.py --thesis thesis` 检查。

本仓库仅收录代码、论文和部分结果摘要。完整复现和 `audit_thesis_release.py` 依赖外部数据及冻结账本。部分历史采集脚本包含付费接口调用，切勿批量运行。离线路由对照使用只读缓存，缺少记录时应停止。请在单独副本中运行实验，以免覆盖已归档结果。
