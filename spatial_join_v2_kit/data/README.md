# 数据准备与目录约定

Git 通过 `.gitkeep` 保留目录。原始数据、分片样本、嵌入、模型和逐条判定由使用者按相应许可单独获取。以下路径相对于 `spatial_join_v2_kit/`。

| 数据集 | 来源与准备入口（位于 experiments/） | 本地目录 |
|---|---|---|
| DBLP-ACM | DeepMatcher Structured DBLP-ACM 归档，`prepare_dblp_acm_data.py`、`run_dblp_disjoint_offline.py` | 原始文件 `data/raw/`，初始划分 `data/dblp_acm_join/`，主实验 `data/dblp_acm_entity_disjoint/` |
| PAWS | Hugging Face `google-research-datasets/paws` 的 `labeled_final`，`prepare_multimodal_data.py` | `data/paws_join/` |
| Oxford-IIIT Pet | torchvision `OxfordIIITPet` 的 trainval 与 test，`prepare_multimodal_data.py` | `data/raw_pet/`、`data/pet_join/` |
| Walmart-Amazon | `lighteval/EntityMatching` 中 Walmart_Amazon，`prepare_walmart_amazon_v3.py` | `results_v3/hard_er_dataset/` |
| CUB-200-2011 | Caltech-UCSD Birds 200-2011，先解压至含 images 和标注文件的目录，再用 `prepare_cub200_v4.py` | `data/CUB_200_2011/`、`data/cub200_join/` |

## 恢复论文使用的划分

优先恢复同一版本的 `left.csv`、`right.csv`、`split_members.json`、`manifest.json` 及分片 CSV。DBLP-ACM、PAWS、Pet 的 `train_cal.csv` 由 `run_v3_five_split.py` 使用固定种子 311 按对象分成早停和概率标定两部分，`val_select.csv` 用于路由选点。Walmart-Amazon 和 CUB-200 使用独立的 `train_es.csv`、`train_platt.csv` 和 `val_route.csv`。所有数据集均保留 `train_fit.csv`、`test_blind.csv`。核验五个分片两两之间左对象、右对象与候选对均无交集。盲测标签仅用于最终计分。

恢复与样本顺序一致的 `data/cache_emb/` 特征，以及 Walmart-Amazon、CUB-200 各自处理目录内的向量。恢复时核对原归档哈希。仅下载公开数据无法保证得到论文中的相同划分与向量。

## 冻结结果

路由复算另需 `results_v3/five_split_e2e_offline.json`、`results_v3/real_udf_calls_deepseek.jsonl`，以及 `results_v2/` 下 `dblp_acm_test_deepseek/` 和 `paws_test_deepseek/` 的 `deepseek_union_predictions.jsonl`。完整审计还需原候选账本、视觉复核记录及其他 V3 结果。仅从授权归档恢复，保持只读，缺失时中止。

仓库根目录的 `data/` 为早期辅助数据和扩展实验预留。上述五个主数据集按表中相对路径放置。
