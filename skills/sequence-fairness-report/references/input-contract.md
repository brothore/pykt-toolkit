# 输入契约

## Manifest

UTF-8 JSON。相对路径相对于manifest所在目录解析，目录换位置时修改manifest路径即可。真实实验manifest含本地路径，应放在日志/分析产物目录；skill里不保存真实数据。

必需顶层字段：

| 字段 | 含义 |
|---|---|
| title | 中文报告标题 |
| scope | dataset、fold、split（development/formal_test/diagnostic）、evaluation_unit、context、min_targets、min_minority 默认 2、1，覆盖所有双类别学生。ddof 固定 0 |
| raw_sequences | 原始序列CSV路径，用于身份审计和训练阈值分组 |
| train_folds / eval_folds | 训练、分析fold列表，非空且不交叉 |
| trials | 全部已有完整预测的配置，不混入未完成训练 |
| sections | 各实验表、对应baseline与比较方向 |

scope推荐：`target_keys=["orirow","qidx"]`，`evaluation_unit="question"`，`target_policy="exclude_first"`。严格题目输入按原序列第二题起逐题审计。概念粒度可声明`evaluation_unit="concept"`；qidx此时必须是唯一展开目标索引，并明确未执行原始逐题标签审计；不能将该pooled称为严格题目指标。

每项trial必须含：`id`（字母数字下划线短横线）、`model`、`family`、`description`（中文改动）、`seed`、`epochs`、`selected_epoch`、`predictions`。未知epoch/seed显式null，不填0；0仅用于确实没有新训练的干预/演示。可附scale、`evidence_files`、`all_results_json`、`expected_metrics`。

`expected_metrics`可声明pooled_auc、primary_n、macro_auc、std_ddof0、range；重算与供给结果差异超过1e-12会失败。`all_results_json`仅用于读取正式同名指标，不由pooled回填。其完整评估口径与当前split不同的部分必须在method_notes中说明，不对混合划分做变化排名。

每项section含 `title`、`baseline`、`trials`（包含该baseline）。省略comparisons时自动比较每个非baseline配置与本表baseline。需要分析“完整模型减去删除模块”时显式写：

```json
{"id":"module_addback","baseline":"removed","candidate":"full","label":"模块加回：完整减删除","evidence_kind":"matched_retraining"}
```

其中两个配置都必须在本表。报告顶部实验表的相对幅度对本表baseline；受益分析严格按每项comparison的方向。每项comparison ID全局唯一。两侧dataset/fold/split/evaluation_unit/context/target_keys必须一致；种子不同默认拒绝，确需非匹配种子比较可显式`allow_seed_difference=true`并披露。

可选：

- `candidate_rule`：默认`dispersion` 在 2/1 下要求逐题 pooled 与宏 AUC 不降、标准差和原始极差均下降，强弱组只作诊断。显式旧筛选范围保留原保护条件；`weak20`为固定弱20%和自身弱20%提高、pooled/macro/强25%不降、标准差/极差不同时恶化。comparison可附`qualified_candidate`作为额外匹配对照/非优化配置门槛，只能收紧、不能覆盖数值检查。

- `analysis`：bootstrap（默认500，可0禁用）、bootstrap_seed（42）、rare_quantile（.25）、feature_quantile（.75）、min_group_n（30）、top_k（5）、bottom_k（3）。群体阈值从训练序列估计，不依据增益调切点。
- `method_notes`：评估、标签隔离、训练接口与部署假设。
- `mechanism_notes`：按family提供假设、证据边界，不能用数值不支持的因果断言。
- `status_notes`：实际完成、暂停、失败、未执行项与后续边界。

完整且可执行的输入例子由 `scripts/make_demo.py` 在指定目录生成。

## 预测TSV

每行一个目标，必需 `orirow, qidx, late_trues, late_mean`。标签仅0/1，概率有限且在[0,1]，目标键唯一。`questions, concepts`若任一侧提供则双方都必须提供且完整一致；同题多KC的均值融合后，概念列表用逗号表示。两侧都缺失时报告披露无法核对这些语义身份，不能声称通过该项审计。

## 原始序列CSV

每行一条独立序列，UID全局唯一。必需 `uid, fold, questions, concepts, responses`；序列内用逗号分隔，多KC用下划线。可选时间戳列 `timestamps`，单位毫秒；缺失时不计算时间特征、不填造时间。存在时必须与序列等长、非负、非递减。没有此列也应按缺失处理。

频次来自训练fold全部题目；未见题频次为0。相关历史覆盖先查询已有历史再更新当前题全部KC，避免当前题多KC互相增加支持。正确率/切换率属于完整标签的事后特征，不是模型输入或标签安全的在线属性。
