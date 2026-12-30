# OPERA 复现与直接指令编码
[**研究时间线 · 14 个关键节点**](TIMELINE.md) · [一页总览](timeline.svg) · [交互版源文件](timeline.html)（下载后用浏览器打开）


[**C26 专题｜学生平均 AUC 提升 5.80 个百分点，整体下降 0.38 个百分点**](C26.md) · [C25–C27 联合实验](improve_result.md)

[完整实验复盘](REPORT.md) 汇总十组开发实验、配对区间和学生退化分析。[Qwen 指令向量操作说明](instruct_embed.md) 介绍直接编码。[早期试跑](progress.md) 保留历史判断。下文开头是初始计划。300 题试跑未达到原定质量门槛，后续全量试验仅作探索，未取得专家验收。

## 初始计划

先锁定本地九章题级划分、seed 42、fold 0。检验同一题级预测头下，加入解释相对仅题干的增量。仅按验证 AUC 选模。原生 KC 对照、论文报告与本地题级对照分列。首批 300 题，结构逻辑合格率至少 99%，检查共性错误和总预算后才扩大。单题最多三次，失败按题保存。人工及外部评审暂跳过，所有模型产物标记探索性。先做 CPU 单 epoch 训练检查，禁止据此选参或宣称正式复现。

首批开发对照使用三年级、DKT、fold 0、seed 42，ID、仅题干冻结、仅题干可训练三组。固定 Adam 0.001、batch 64、隐藏维 64、dropout 0.2，最多 200 epoch，验证 AUC 提升超过 0.001 才更新，耐心 10。三组采用同一主干、预测头结构和随机种子，均不读取正式测试成绩。待全解释向量通过覆盖率检查后再加入两组 Full OPERA。

## 目录和执行

官方参考代码为 pykt-team/pykt-toolkit 的 ceac31f 及后续修复，核对 main ccbaf37 和 youh_dev 7be8657。工程代码保留在 scripts/opera，使用当前项目的 SAKT 注意力块、DKVMN 参数层及 AKT、SimpleKT 的 Architecture。训练入口独立，不修改旧版 pyKT 注册表。环境为 Python 3.12、PyTorch 2.8、CUDA 12.4 工具链、A10。已有环境直接用下方 R。新环境在空的外部目录运行 bash /root/pykt-toolkit/scripts/opera/setup.sh，需预装 torch、numpy、pandas、scikit-learn 及 pyKT 依赖。仅在已批准预算内运行。

以下示例按单任务列出，正式长任务用 tsp 加 job.py，启动前核查资源。已有结果请更换输出目录。示例为三年级。四五和七年级使用 45、7 子目录，原始数据分别为 grade5、grade7，编码器为 zh。

```bash
cd /root/pykt-toolkit/scripts/opera
export PYTHONPATH=/root/pykt-toolkit CUDA_LAUNCH_BLOCKING=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
R=/data/opera-review
P=$R/env/bin/python
D=/data/pykt_datasets/data
$P prepare.py $D $R/items
CUDA_VISIBLE_DEVICES='' $P -m unittest test_schema
CUDA_VISIBLE_DEVICES='' $P smoke.py $R/items/3
CUDA_VISIBLE_DEVICES='' $P test_pipeline.py $R
tsp -L opera-pilot $P job.py $R/pilot3 14500 $P -u pilot.py $R pilot3 100
```

pilot.py 最后一个参数是每个数据集抽取的题数，固定种子按题打乱，三组交错处理。只监听本机 18537。每题成功后原子写入，重启检查请求身份并跳过成功题。失败保留 .fail0 到 .fail2。改变提示或模型时应使用不同产物根目录。试跑通过后才考虑全量，参数大于最大题库即可覆盖全库。中途停止可按题恢复，进行中的单次请求重算。job.py 适用本机 cgroup v1 和单卡，停止只针对自己的进程组。

```bash
# 仅题干独立执行。full 需要所有可用题均已有有效解释。
$P encode.py $R/items/3 $R/models/bge-large-en-v1.5 $R/text/3 --mode text
$P encode.py $R/items/3 $R/models/bge-large-en-v1.5 $R/data/pro_emb/qid_final/3 --mode full --qa exploratory-unreviewed
$P ablations.py $D $R --fold 0 --seed 42
# 上述命令仅打印候选训练命令。选定计划后逐项排队。
tsp -L opera-dkt $P job.py $R/trace-dkt 1100 $P -u train.py $D/jiuzhang_grade3 $R/items/3 $R/run-dkt --device cuda --mode text --semantic $R/text/3
# 训练完成后用 CPU 计算独立开发窗口
CUDA_VISIBLE_DEVICES='' $P windows.py $R/run-dkt
```

训练按完整 epoch 保存模型、优化器、选模及随机状态。中断后以相同参数重启，未完成的 epoch 重做。无 AMP 或学习率调度。训练按原有 train_valid_sequences_quelevel.csv 选模。windows.py 在原始开发 fold 上调用 pyKT 的 generate_window_sequences，按原始 UID、题号、标签对齐后生成 validation_window/all_results.json。联合题目单输出按 Python round4。正式测试仅在冻结方案后显式给 train.py 传 --test，读取原题级测试窗口。预测保存为每个 UID 的有序三元组列表，依次是紧凑题号、标签、概率。窗口推理中断需重做该次评估。

## 数据、质量和差异

- 逐个还原 keyid2idx.json 中被下划线分开的题号，按既有训练验证、测试序列首次出现次序建立独立 map.json。核对 data.txt 中每个原始 UID 的题序和正误。不能直接把紧凑向量放入旧版模型使用。保留原数据划分，固定测试学生加训练验证五折与论文描述的轮换测试五折有差异。原始交互数与论文相符，学生计数及七年级题数不完全一致，未重建作者切分。
- 生成输入白名单不含 UID、学生选择、作答正误、作答时间、难度或统计量。以唯一原始 question_id 填写 jy_question_id，便于检查行身份。论文仅提供英文译本和示意 Schema，这里按附录重写中文指令，使用 Qwen3.5-9B Q8_0 关闭额外思考，非论文 235B。对超 12000 字的题停止并要求清理，本地未触发。没有图像推理，依赖缺失图形的题可能出现错误。
- review.py ITEMS SOURCE FORM.json 在完整生成后按题库难度和选项数分层抽取 200 道，选项数是题型代理。独立评委分别填写副本中的四个整数评分和幻觉布尔值。review.py ITEMS SOURCE REPORT.json A.json B.json 核对相同题目、解释和评分，分评委计算加权均值减 0.5 倍加权总体变异系数，每方均需分数至少 4 且幻觉率严格低于 7%。评审人员独立性由组织者核实。未通过应分析后以新版本重新生成受影响批次。当前按用户要求仅做结构及逻辑检查，未接入外部评委，本地结果均标探索性。
- BGE 按英文和中文选用不同 large-v1.5 权重，论文未明确语言检查点。每个选项的文本取 reasoning、知识点掌握程度及错误类型、描述和建议，不重复拼接同义字段。对题干及各选项单独编码，取未归一化 CLS 的等权平均。无语义题目统一在 data/no_q.json 中声明，全量中文题干对照覆盖所有题，解释组另有缺失，见复盘。未知缺失、解释未完成或向量校验失败均中断。
- 论文公式 1 采用拼接，DKT 直接输入 2d 的 LSTM，其他骨干新增 2d 到 d 的适配层。公式 2 的统一头使用 Linear、ReLU、Dropout、Linear 和 BCEWithLogitsLoss。DKT 的 --fusion add 复核官方相加路径。官方 SAKT 和 DKVMN 也用加法且有专属预测层。此实现统一题级头，不引入额外 KC、Rasch 和辅助损失，注意力保留目标题查询。论文逐模型逐数据集超参数未公开，先使用 seedwandb 固定设置。冻结只作用于语义表，投影和缺失题随机表示保持可训练。

当前试验使用 pilot3。三年级英文题采用英文指令，其他数据集使用中文指令。pilot_encode.py ROOT TRIAL 对成功样本建立隔离的小题库，复核真实生成向量的反向传播，不作为学生成绩。audit_pilot.py ROOT TRIAL 汇总格式通过情况和需核查的重复、短解释等迹象。compare.py BASE OTHER... 读取独立开发窗口结果，核对同一试验的成对目标并记录变化。

## 中文原题分支

在外部独立目录运行新试验。original_bank.py ROOT RAW_CSV DEST 读取原题库、原始三年级 grade_3_data_en.csv 两种语言字段，以及既有 300 题抽样，逐一核对标签序列，按原题号生成中文视图。三组题库共享原有的题号映射，抽样清单为 DEST/items/pilot_ids.json，三年级语言标记为 DEST/items/3/language.json。DEST/models 和 DEST/build 可分别链接已有模型和构建目录。编码三年级时用中文 BGE。不要将英文 BGE 结果复制给中文题库。

pilot_report.py ROOT TRIAL 在整批结束后统计含失败重试的 token 数，记录通过次数、缺失题号、警告和通过样本校验值。即使未达到 99% 也可以生成诊断报告。单数值比较、简单二元算术和“结果与选项不匹配”均仅作待复核标记，规则未发现错误不能证明推导正确。

## 对异常题进行单次诊断

V4 试验根目录为 /data/opera-review/v4，生成记录为 /data/opera-review/pilot4。在生成结束并用 pilot_report.py 核验后，pilot.py /data/opera-review/v4 ../retry4 100 --review 只处理失败、自动告警或正确答案解释超过 240 字符的题，合并去重后上限 60 题。每题仅一次，启用本地 Qwen 思考模式，额外思考预算 1250 token。模型输出每个 KC 的掌握度，代码从字典键生成 involved_kcs，从 error_types 展开 formatted_analysis。后处理不补评分。原始试跑与诊断目录分离，重新校验后的记录仍需要内容审查，不能用作独立评委结果。job.py 的超时与显存、内存保护适用于这些 GPU 任务。

candidate_check.py ROOT TRIAL RETRY DEST 只用于试跑诊断。传入 $R/v4、$R/pilot4、$R/retry4 和全新目录，程序检查试跑审计校验值，拒绝未通过的重试样本，逐题登记来源，独立编码并验证语义梯度。该目录不可当作整套 KT 数据的向量目录。
