# AKT 公平性机制迁移

本批将 UKT、MTKT、LEFOKT-AKT 的候选机制分别应用于 AKT。先重训原生 AKT baseline，再在相同开发验证目标上比较；不复用 GRU 的 baseline 数值。

- [00 实验方案](00_实验方案.md)：最优参数来源、四个方向、每方向最多三轮、候选暂停条件、指标和资源安排。
- [01 完整结果汇总](01_结果汇总.md)：按统一skill模板生成，包含全部11个配置、baseline、改动、绝对指标与变化、10项受益/退化序列分析、分组、极差端点、方差解释和机制复盘。
- [02 实现验收与机制边界](02_实现验收与机制边界.md)：哪些部分来自参考模型、哪些是简化迁移，以及已通过的检查。
- `03_批次复盘.md`：全部方向结束、原始预测审计通过后自动生成；尚未生成时不能据此声称整批完成。
- [04 报告复核结论](04_报告复核结论.md)：人工分析的可再生成来源，已完整合并到01报告，读者不必另读才能理解结论。

固定模板及可携带工具：[sequence-fairness-report skill](../../skills/sequence-fairness-report/SKILL.md)。本批已自然结束，旧简表已留本地SHA快照；新版报告用以下入口生成，旧 `report_akt_campaign.py` 只用于历史复现，不应覆盖新版完整报告：

```sh
CUDA_VISIBLE_DEVICES='' python scripts/qikt_switch/report_akt_campaign_v2.py \
  --root logs/akt_mechanism_v1_20261115
```

工具会核对原始预测、标签及全部主指标，保存训练fold阈值和每项比较缓存；分析产物仍位于本地 `report_v2/`，不加入Git。

本地完整产物：`/data/pykt-toolkit-archive/akt_mechanism_v1_20261115/`，仓库软链接 `logs/akt_mechanism_v1_20261115/`。`queue.json` 保存实际tsp任务ID、命令和依赖；`summary.json` 保存所有完成结果及详细保护/不确定性指标；`cache_input_audit.json` 验证两份原生缓存的输入、标签、时间、选择掩码与全部时间桶都与CSV一致。

查看队列：

```sh
TS_SOCKET=/tmp/pykt-akt-mechanism-20261115.sock tsp
```

停止训练应给 `runs/<方案>/progress.json` 记录的训练子进程PID发送 SIGTERM，让其完成当前epoch并保存完整检查点；父任务会将退出130记录为stopped。先确认进程归属，不把杀死tsp服务端或父调度器当作安全停止接口。确认旧进程已退出后，可用相同root/family命令重新通过tsp提交，恢复未完成轮次。已完成预测不重复生成，身份不符会拒绝覆盖；不要在仍有同一family运行时重复提交。

本批首先报告开发验证结果，正式 `windowauclate_mean` 缺失时明确标注。时间方案对当前事件时间可用性的假设、展开概念原生训练语义及单seed筛选限制均保留披露。
