# Qwen3-Embedding-0.6B 教学指令实验

在 scripts/opera 目录使用 full3 既有环境与数据。复用 v4/items/3 的原始题库、v4/text/3 的 BGE 题干向量及已验证开发集基线。embed1/files.json 记录 ModelScope Qwen/Qwen3-Embedding-0.6B 文件标识与 SHA-256，使用 provision.fetch 校验 config.json、tokenizer_config.json、tokenizer.json、vocab.json、merges.txt、model.safetensors，放入 models/Qwen3-Embedding-0.6B。已完成的运行目录保留，修改方案请换新目录。

通过 tsp 分别运行 python -u instruct_embed.py 0 和 1。两路内部按题干、整题顺序执行，首轮达到四指标条件即停。整题在此用 full 标记，指直接编码静态题目字段，区别于论文逐选项解释平均。实际文本、指令和覆盖率见 vectors 下 inputs.json、identity.json 与 manifest.json。Qwen 取左填充末 token，模型 config 中终止符为 151643。按 BGE 题干向量平均范数统一缩放，避免单位向量与未归一化向量的尺度差异。该尺度来自完整静态题库，不含学生记录。未做监督式编码器微调。

同一输入、模型和源码下可复用已完成 512 条分片，最后一片可能较短。中断时当前未写完的分片重新计算。训练沿用 train.py 的 epoch 检查点，窗口验证中断则重做该组验证。完成后用 CUDA_VISIBLE_DEVICES='' python instruct_report.py 审计开发目标、配对区间和学生分组。详细报告仅留本地。不能用此实验断言模型学会了可读的解释，也未设置无关指令安慰剂对照。
