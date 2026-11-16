"""CPU progress ledger and one final report after queued directions terminate.

This observer never kills, restarts, requeues, evaluates or trains GPU tasks.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prediction_progress import atomic_json,digest

GPU_SOCKET='/tmp/pykt-gru-data-v1-20261115.sock'
WINDOW_NAMES=['WB','WS20','WS50','WR','WP','GS']


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default


def progress(root,repo):
    design=read(root/'design.json');groups=[]
    for name,definition in design['families'].items():
        state=read(root/'families'/name/'state.json',dict(status='queued',rounds=[]))
        groups.append(dict(name=name,description={'D0_native':'原始模型原样重现','S0_uniform':'相同片段预算均匀重采样','S1_low_state':'低正确率历史增采样','S2_turn':'真实正误转折历史增采样','C1_curriculum':'容易到困难混合课程','N5_rare':'训练低频题覆盖','N4_uid_balance':'原始UID均衡'}.get(name,'仅训练池内部交叉预测，不用开发fold0'),maximum=len(definition['strengths']),**state))
    state=read(root/'expert_phase/state.json',dict(status='queued',rounds=[]))
    groups.append(dict(name='E',description='弱训练序列专家→有优势才蒸馏，含同起点回放对照',maximum=7,**state))
    descriptions={'WB':'切片边界补真实前缀，含3个匹配短前缀对照','WS20':'同目标20题历史；共享完整历史对照','WS50':'同目标50题历史；共享完整历史对照','WR':'同目标相关KC历史；共享完整历史对照','WP':'相关→半干扰→完整历史，含共享静态混合对照','GS':'训练统计模拟学生，与同模板真实答案回放比较'}
    for name in WINDOW_NAMES:
        registered=(root/'window_queue.json').exists() if name in WINDOW_NAMES[:4] else (root/({'WP':'progressive','GS':'simulation'}[name]+'_queue.json')).exists()
        state=read(root/'window_campaign'/name/'state.json',dict(status='queued' if registered else 'not_registered',rounds=[]))
        groups.append(dict(name=name,description=descriptions[name],maximum={'WB':6,'WS20':3,'WS50':3,'WR':3,'WP':4,'GS':6}[name],**state))
    # Retired failed launch states must not hide a queued replacement. Only
    # observe its ID; this observer never submits or retries experiments.
    recovery=read(root/'queue_recovery01.json',dict(jobs=[]));pending_recovery=[]
    for job in recovery['jobs']:
        status=subprocess.check_output(['tsp','-s',str(job['id'])],env={**os.environ,'TS_SOCKET':GPU_SOCKET},text=True).strip()
        if status in ['queued','running']:
            pending_recovery.append(job['id'])
            for group in groups:
                if group['name']==job['family'] and group['status'] in ['failed','stopped']:
                    group['retired_launch_status']=group['status'];group['status']=status+'_replacement_launch'
    runs=[]
    for out in sorted((root/'runs').glob('*')):
        trained=read(out/'training_complete.json');balance=read(out/'balance.json');ongoing=read(out/'training_progress.json')
        if trained or balance or ongoing:
            runs.append(dict(name=out.name,path=str(out.resolve()),trained=bool(trained),evaluated=bool(balance or (out/'native_oof/validation_results.json').exists()),candidate=bool(balance and balance.get('weak20_candidate')),training_progress=ongoing))
    registrations=[];maximum=0
    for name,key in [('queue','maximum_trainings'),('expert_queue','max_extra_trainings'),('window_queue','max_trainings'),('progressive_queue','maximum_trainings'),('simulation_queue','maximum_trainings')]:
        d=read(root/(name+'.json'))
        if d:registrations.append(name);maximum+=d[key]
    states={g['name']:g['status'] for g in groups};terminal=all(s in ['completed','failed','stopped'] for s in states.values()) and not pending_recovery;completed=sum(r['trained'] for r in runs)
    record=dict(updated=time.time(),groups=groups,runs=runs,training_upper_bound=maximum,trained=completed,evaluated=sum(r['evaluated'] for r in runs),point_candidates=[r['name'] for r in runs if r['candidate']],
        registrations=registrations,all_registered_directions_terminal=terminal,failed=[g['name'] for g in groups if g['status'] in ['failed','stopped']],
        limitations='Adaptive rounds and gated distillation may be skipped; upper-bound percentage is not scientific success or fraction of all catalogue ideas completed')
    atomic_json(root/'execution_ledger.json',record)
    stamp=datetime.now().astimezone().isoformat(timespec='seconds')
    lines=['# 训练数据研究执行总账','',f'更新时间：{stamp}。本表由CPU观察器更新；训练及评估不中断。','',
        f'已登记完整训练上限 **{maximum}次**，实际完成训练 **{completed}次**，完成对应评估 **{record["evaluated"]}次**。上限含对照与4份OOF；遇初步候选后跳过剩余轮次，专家无优势时跳过蒸馏，因此不能把“已完成/上限”当最终方案完成率。',
        '', '| 方向 | 做了什么 | 当前状态 | 已结束方案轮次 | 本方向训练预算 |','|---|---|---|---:|---|']
    for g in groups:
        budget='最多'+str(g['maximum'])+'次'
        if g['name'] in ['WS20','WS50','WR']:budget+='；另共用3次完整历史对照'
        lines.append(f"| {g['name']} | {g['description']} | {g['status']} | {len(g.get('rounds',[]))} | {budget} |")
    lines+=['','当前tsp登记保存在本地`queue.json`、`expert_queue.json`、`window_queue.json`及各后续`*_queue.json`。共享对照只算一次，不把2步预检、CPU单测或已存预测分析算完整训练。',
        '', '## 全部想法如何对应','', '| 原目录 | 当前检验/边界 |','|---|---|',
        '| A01/U01/M01/M03/N03 | 共用训练内部OOF、弱专家与真实数据蒸馏；额外训练对照E0只训练一次。当前教师优势来自开发集筛选，不宣称独立教师泛化验证。 |',
        '| A02/A06/U02/M02 | S2真实转折、S1薄弱历史、C1混合课程分别检验，不重复生成相同实验。 |',
        '| A03/A04/A05/N07 | WS20/WS50、WB、WR覆盖短历史、边界与相关历史；N07只覆盖确定性缩短历史，随机缺失尚未单独测试。 |',
        '| U03/M04 | WP逐步加回真实干扰历史；不是严格扩散模型。 |',
        '| A08/M05统计部分 | GS统计模拟与真实模板回放对照；混合训练不等于已完成独立模拟预训练。 |',
        '| N04/N05/N06 | UID均衡、低频覆盖与生成数据质量审计；原始数据不删除、不覆盖。 |',
        '| A07/N01/N02 | 多模型软监督、可救弱例路由及分类型专家尚未单独实施；已有单专家不等于这些方案都完成。保留到初批复盘后决定，避免无证据重复扩网格。 |',
        '| U04/M05大模型部分 | 本地缺可用LLM及题目语义材料，条件未满足；未计入已训练或完成。 |',
        '', '## 执行与结果入口','',
        '- [全部原始想法与冻结协议](00_方案全集与执行协议.md)','- [专家规则](01_专家执行补充.md)','- [完整数值与逐序列结果](02_结果汇总.md)','- [真实历史多视图](03_窗口多视图执行补充.md)','- [渐进历史及统计模拟](04_渐进历史与模拟数据执行补充.md)',
        '', 'GPU沿用本批实测单路连续训练，CPU数据准备、审计与报告并行。双路总吞吐实测约为单路51%，因此不为了提高忙碌率而延长总完工时间。未终止或重启现有训练。',
        '', '模型/Adam/RNG/epoch选模状态保存在每个run完整检查点中；评估按分片续做。失败会明确标记，不自动无限重试或将失败依赖当成功。正式`windowauclate_mean`缺失时仍明确缺失，本批开发窗口AUC不冒名替代。']
    target=repo/'docs/QIKT_GRU_弱20训练数据研究/05_执行进度与方案对应.md';temp=target.with_suffix('.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(target)
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--watch',action='store_true');a=p.parse_args();root=a.root.resolve();repo=Path(__file__).resolve().parents[2];start=time.time()
    while True:
        record=progress(root,repo)
        if not a.watch:print(json.dumps({k:record[k] for k in ['trained','evaluated','training_upper_bound','failed']},ensure_ascii=False));return
        if record['all_registered_directions_terminal']:
            with (root/'final_report.log').open('a') as log:subprocess.run([sys.executable,str(Path(__file__).with_name('report_gru_data_v1.py')),'--root',str(root)],stdout=log,stderr=log,check=True)
            atomic_json(root/'finalization.json',dict(status='finished_with_failures' if record['failed'] else 'bounded_campaign_finished',ended=time.time(),ledger_sha256=digest(root/'execution_ledger.json'),failed=record['failed'],research_complete=False))
            return
        if time.time()-start>172800:
            atomic_json(root/'finalization.json',dict(status='bounded_observer_timeout',time=time.time()));return
        time.sleep(30)


if __name__=='__main__':main()
