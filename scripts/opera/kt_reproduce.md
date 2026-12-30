## 实验方法和复查入口

### 这轮改变了什么

这轮只替换进入 KT 的初始语义表，后端采用项目 scripts/opera 的五个骨干和原有预测头。对照为 Qwen3-Embedding-0.6B 无指令整题，输入含题干、选项、标准答案和知识点。所有题均有语义。未使用额外的监督难度分支，也未把上一轮短历史分类器的输出喂给 KT。本轮衡量在强语义基线上换输入的边际价值，不能据此计算相对随机 ID 的总收益，也没有重现论文的 235B 生成与 BGE 流程。

- 全题库组覆盖 9,292 题。process 关注解题操作和顺序，load 关注语言和运算负荷。clean 把正确项单列、错误项按文本排序并去除位置标签，trap 在相同文本上增加易错原因对比指令。guide-all 为此前通用指令。mean 融合 process、load、trap 三个单位向量，blend 再与原整题融合，stemmix 为原整题与题干融合。contrast 分别计算前两种相对原整题和 trap 相对 clean 的单位差分方向，汇总归一后与原整题等权融合。各组合均恢复原尺度，不使用之前短历史分类器专用的中心化步骤。
- 生成组来自先前本地 Qwen3.5-9B 的题目级小样本。C19 比较给答案的要求与障碍、盲答步骤及带证据的变体。C20 检验独立解题、技能以及附加练习和误区。C21 检验正反序技能选择，C22 检验前驱与结构，C23 检验主次技能计划。按题号和原始题面核对来源，按字段做结构、答案与简单算式检查，未做专家逐题复核。每题选定字段合成一段教学文本独立编码，与原整题单位向量相加、归一并恢复尺度，未覆盖题保留原始向量。各组覆盖不同，不能直接据此给生成模板排序。
- 错配对照只在 C21 正序的 48 题内置换新增教学向量，固定随机种子 2424，逐题确认向量变动。同题面指令对照采用 trap 减 clean。两类归因检查及增加的训练种子均为看过首轮结果后的补充检查。一次置换不能代表所有随机扰动。

### 训练和评估

九章三年级 jiuzhang_grade3，训练折 1–4，开发折 0。相同骨干内固定随机种子、题目映射、训练数据、可训练语义表与投影、concat、隐藏维度 64、batch 64、dropout 0.2、Adam 学习率 0.001。上限 200 轮，沿用原开发 AUC 改善超过 0.001 的选模规则，耐心 10 轮。早停与比较使用同一开发折，未打开正式测试。轮数和最佳轮次逐项列在表中。

逐次从 validation_window/all_results.json 读取 windowauclate_mean，并用逐题结果核对。按学生、题号、标签和窗口顺序配对，late_mean 后 Python round4。95% 区间用同一批 327 人配对有放回抽样 2,000 次。三种子均值在每次抽样内先算各自 AUC 差再平均，未把学生重复计为三倍样本。区间只反映给定模型时学生抽样的不确定性，不涵盖重新训练、多方案筛选或换折的不确定性。

### 本机复查

工作目录为 /root/pykt-toolkit/scripts/opera。结果根目录为 /data/opera-review/kt_bridge。原始向量来自 embed1/vectors 和 cold_views。本轮 texts.json、lines.json、pilot_encoded.npy、vectors、runs 均保存在结果根目录。每次训练对应 runs/种子/骨干/方案，保留最佳与末轮权重、优化器、逐题预测和评估。分享包只含汇总与项目增量代码，依赖现有仓库、数据、模型和上游生成文件，不含个人预测和权重。

以下是复查已完成模型的 CPU 命令。首次复现实验应在独立输出目录使用 kt_material.py 和 kt_control.py build 构造向量，按 kt_bridge.py fit 与 eval 分别训练和复查，补充组使用 kt_control.py fit、eval 和 kt_repeat.py fit 7、fit 2026、check。训练通过 tsp 分批排队，原任务编号仅用于查账，重新运行时必须生成新的依赖编号。不要直接重放旧队列脚本。

```bash
source /data/opera-review/full3/env.sh
export CUDA_VISIBLE_DEVICES=''
"$P" kt_results.py refresh
"$P" kt_scope.py
"$P" kt_within.py
"$P" kt_paired.py
"$P" kt_pack.py
```

metrics.csv 是主矩阵，paired.csv 给出按种子和对照配对的差值与区间，repeat.csv 和 controls.csv 保存复验原值。scope.csv 将直接命中、仅历史命中和窗口未命中分开，pairs.csv 分解同学生与跨学生排序贡献。runs.csv 给出所有权重与预测校验值、优化器步数和轮次。原始任务记录见 phase1 至 phase5。
