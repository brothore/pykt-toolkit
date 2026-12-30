## 前端设计与复算说明

所有比较以同一套无指令 Qwen3-Embedding-0.6B 整题向量为参照。使用本地权重，bf16 推理，取末尾有效 token 的隐藏状态，沿用原编码器的范数缩放、全题库无标签中心化和单位归一化。题库预先可见，无法由此证明对完全未知题库的泛化。各组向后端传递一张 9292 × 1024 的矩阵。向量模型不生成答案或显式标签。

|名称|操作|能回答的问题|
|---|---|---|
|plain-all|题干、原顺序选项、答案字母、知识点|原对照|
|guide-all|相同题面，旧通用 KT 指令|通用任务说明是否有帮助|
|process|相同题面，区分记忆、理解、执行和多关系分析，提示关注先修技能与步骤顺序|侧重认知操作是否有益|
|load|相同题面，聚焦语言、数量关系转译、计算、单位转换与中间状态|侧重任务负担是否有益|
|clean|去掉选项字母，直接给出正确项文本，干扰项按文本排序|去除位置、重新排列题面和显式呈现答案的联合影响|
|trap|与 clean 同题面，加入干扰项误区指令|与 clean 比较可单独检查该指令|
|mean|process、load、trap 三个单位向量相加后归一化|多视角直接平均|
|blend|原整题和 mean 分别单位化，相加后归一化|保留原语义并叠加多视角|
|stemmix|原整题与仅题干分别单位化，相加后归一化|增加题干的相对权重|
|contrast|对三种指令各自减去同题面的无指令单位向量，将三个差向量分别单位化、相加、再单位化，最后与原整题单位向量相加并归一化|指令带来的方向变化是否比全文平均更有效|

这些指令是面向小学数学的实验性拆分，未使用教师标注的认知层级、认知负荷分值或学生真实误区。仅可解释为改变编码侧重点。所有向量组合均在中心化之前完成。具体英文指令见 cold_views_encode.py，旧指令见 instruct_embed.py。

### 运行

依赖本项目 scripts/opera 及本地 full3 数据、权重、C17b 缓存。先加载 /data/opera-review/full3/env.sh。通过 tsp 依次执行下面四个 GPU 命令。之后在 CPU 执行其余命令。原始静态文本与向量、各折排除集、树权重、逐题概率与日志保存在 /data/opera-review/cold_views。分享包不含学生记录、题库、权重或向量。

```bash
"$P" cold_views_encode.py process
"$P" cold_views_encode.py load
"$P" cold_views_encode.py clean
"$P" cold_views_encode.py trap
export CUDA_VISIBLE_DEVICES=''
"$P" cold_views_fit.py plain-all guide-all process load clean stemmix trap mean blend contrast
"$P" cold_views_report.py
"$P" -m unittest discover -p 'test*.py'
```

原有 C17b 代码与缓存只读。每个外折仅使用另外四折估计验证题目的难度，训练样本的难度还要排除学生自己的整折。下游代码和超参数固定，权重按各组输入重新估计。原对照的五个外折、十个内层排除组合的先验及 6,803 个折外预测都进行逐值相等断言。阶段可按编码分片、先验排除集和树的单折恢复，未完成的单元会重做。
