---
name: sequence-fairness-report
description: Generate and audit sequence-level AUC fairness reports from saved predictions, including matched baselines, complete experiment tables, beneficiary and regression groups, tail protection, endpoint sensitivity and mechanism review. Use for knowledge-tracing ablation or module-transfer result summaries; does not train models or select experiments from test labels.
---

# 序列表现均衡实验报告

将已有预测与实验元数据整理为可独立阅读的中文报告。模板依据 pykt 的三参考模型消融与双GRU融合汇总，适用于其他主干；不预设迁移模块有效。

## 使用

先读项目约定和 [输入契约](references/input-contract.md)。通过manifest声明当前划分、计分单位、上下文、主子集、每项对照方向、训练epoch/seed及原始预测路径；缺失元数据用null披露，不推测补齐。对开发、正式测试、原生概念展开和严格题目评估分别报告。

运行环境：Python≥3.10；依赖见本目录 `requirements.txt`。脚本自包含，不依赖仓库外源码、用户数据、绝对安装路径或pykt包。以下命令从项目根目录执行；在其他仓库中使用本skill实际所在路径。

```sh
CUDA_VISIBLE_DEVICES='' python skills/sequence-fairness-report/scripts/build_report.py \
  --manifest /path/to/manifest.json \
  --output-dir /path/to/local_analysis \
  --report /path/to/report.md
```

pykt AKT式目录可用适配器生成manifest；其他目录按输入契约提供，无需修改计算内核：

```sh
python skills/sequence-fairness-report/scripts/prepare_pykt_campaign.py \
  --root /path/to/campaign --output /path/to/manifest.json
```

脚本使用CPU；长程运行遵守项目tsp和资源规则。SIGTERM/SIGINT在比较边界保存停止状态；同输入、同源码重跑复用已完成比较缓存，已开始但未提交的计算会重做。输入身份改变进入新的分析版本，不覆盖旧版。分析目录留在本地，不提交预测、数据、缓存或运行日志。

## 必须保留的口径

- 2026-12-14 起主线采用 question、min_targets=2、min_minority=1、ddof=0 和 dispersion。核验 orirow 与 UID 映射，先融合同题概率再 Python round4，每个有效目标一次。单类学生保留整体贡献，学生统计覆盖全部双类别学生且等权。整体和学生平均 AUC 不降、标准差和原始极差均下降才列入点候选。弱强组、20/5 与 50/10 只作诊断。历史 manifest 保留其显式阈值，新增报告重算对照。

- `windowauclate_mean`仅取提供的`all_results.json`同名字段；缺失就标缺失。开发pooled AUC等字段不替代它。
- 每个实验表包含baseline同行、中文改动说明、全部完成轮次、绝对值、相对幅度与最优加粗。AUC百分比带正负号，标准差/极差缩减用↑、扩大用↓。加粗最低标准差不代表推荐。
- 比较前核对完整目标ID、标签、可用题目/KC身份；禁止inner join丢掉不匹配序列。题目评估另外核对原始序列覆盖与每个目标标签。
- orirow AUC单类别未定义，不填0.5。主子集及ddof=0明示，pooled与序列宏统计范围明示。
- 固定baseline弱/强组与模型自身尾部都保留。逐序列退化、95%配对区间、极差端点、中央90%跨度和去端点极差并列，避免把压低强序列或少数端点变化当成全面补弱。
- 频次和分位阈值只来自训练fold。完整序列正确率、切换率、真实AUC与极端UID只用于事后解释，不能成为训练/测试路由标签。小组、重叠组及多轮筛选限制明示。
- 报告生成后做人工复盘：区分观察、可能机制、因果证据；固定权重干预不是删除后重训，组合模块缺少匹配消融不能拆分归因。用[报告检查项](references/report-contract.md)核查。

## 模板与人工结论

固定结构见 `assets/report-template.md`。脚本自动生成数值、群体表、极端UID及端点/方差分析；人工结论可写到单独Markdown后，用 `--review-notes <file>` 合并。`--render-only`读取已经审计的分析并核对输入SHA，避免重复计算；模板/渲染改动可用此方式发布。不要直接手改生成报告而不保存可再生成的结论来源。

```sh
python skills/sequence-fairness-report/scripts/build_report.py \
  --manifest /path/to/manifest.json --output-dir /path/to/local_analysis \
  --report /path/to/report.md --review-notes /path/to/review.md --render-only
```

## 验证和携带

```sh
python -m pytest skills/sequence-fairness-report/tests -q
python skills/sequence-fairness-report/scripts/make_demo.py --output-dir /tmp/fairness-demo
```

演示数据完全合成；随后用上述build命令分析其manifest，不能作为研究结果。上传Git时整体保留本文件夹的说明、agents、assets、scripts、requirements和tests；不包含`.pyc`、缓存、真实预测或数据。项目文档更新若可能与仍在运行的自动汇总器冲突，先写临时报告，待自然完成后在报告锁内发布，不停止训练、不修改封存运行源码。
