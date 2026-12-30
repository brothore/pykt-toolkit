"""C19 C. Blind diagnosis with explicit prerequisites and evidence anchors."""
from edu_generation import obj,enum,S

def revise(keys):
    prompt="""为三年级数学题制作可核验的教学卡，中文短语，禁止猜测学生经历。不要复述题目。
先判断条件。缺关键图或已知量不足时 status=不足，choice 与 distractor 均填 ?，level=不足，steps=[]，barrier 写缺失证据，其余字符串留空。不得用选项补条件。
若条件充分：
1. cue 从原题逐字摘录决定解法的最短连续片段。skill 写必须保留的具体操作。level 取最高要求：回忆事实、解释概念、执行固定运算、分析多关系。steps 每项只写一条可验算的短式或规则，最多六项。分类计数要覆盖等号和最小边界。反向提问先核对求对还是求错。choice 选唯一答案。
2. barrier 写最关键的障碍。mistake 只允许一个具体错因，写出错误操作及其实际结果，不能补造数字凑答案。wrong 写错误结果对应的选项全文（不含字母），distractor 写对应字母。若无法精确匹配、存在多重假设或题干要求选错误说法，则 mistake 和 wrong 置空，distractor 填 ?。
3. 通过给出一个中间条件、去掉无关情境或减小计算量来简化，removed 写被去掉的负担。easier 给出能独立作答的短题，不依赖原选项，保留 skill，不能直接给出所求答案。result 写简题的确切答案。"""
    schema=obj(status=enum(['不足','充分']),cue=S,skill=S,level=enum(['记忆','理解','执行','分析','不足']),
               steps=dict(type='array',items=S,maxItems=6),choice=enum(['?']+keys),barrier=S,mistake=S,
               wrong=S,distractor=enum(['?']+keys),removed=S,easier=S,result=S)
    return prompt,schema
