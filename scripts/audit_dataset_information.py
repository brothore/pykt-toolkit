"""Read-only, standard-library audit of the three locally installed KT datasets.

Run: CUDA_VISIBLE_DEVICES='' python scripts/audit_dataset_information.py
Outputs aggregate evidence to logs/dataset_information_audit_20261117/.
No student identifiers or answer texts are exported. Large Task 1/2 interaction
and answer tables are inventoried by schema only; Task 3/4 is audited in full.
"""
import ast
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/dataset_information_audit_20261117'
MISSING = {'', 'nan', 'null', 'none', 'na'}


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def present(value):
    return value.strip().lower() not in MISSING


def summary(values):
    v = sorted(values)
    return {'min': v[0], 'median': v[len(v)//2], 'p90': v[int((len(v)-1)*.9)],
            'max': v[-1], 'mean': sum(v)/len(v)} if v else {}


def table(path, categories=(), unique=()):
    nonempty = collections.Counter()
    cats = {k: collections.Counter() for k in categories}
    sets = {k: set() for k in unique}
    n = 0
    for row in rows(path):
        n += 1
        for k, v in row.items():
            if present(v):
                nonempty[k] += 1
            if k in cats:
                cats[k][v] += 1
            if k in sets and present(v):
                sets[k].add(v)
    return {'rows': n, 'nonempty': dict(nonempty), 'categories': cats,
            'unique_counts': {k: len(v) for k, v in sets.items()}}


def mapping_stats(mapping):
    dist = collections.Counter(len(v) for v in mapping.values())
    reverse = collections.Counter(c for cs in mapping.values() for c in cs)
    return {'questions': len(mapping), 'concepts': len(reverse), 'kc_per_question': dist,
            'mean_kc_per_question': sum(k*v for k,v in dist.items())/len(mapping),
            'questions_per_concept': summary(list(reverse.values()))}


def supplement(report):
    """Small structural checks, also runnable without repeating the large scans."""
    names=collections.defaultdict(set)
    for r in rows(ROOT/'data/assist2009/skill_builder_data_corrected_collapsed.csv'):
        if present(r['skill_id']) and '_' not in r['skill_id'] and present(r['skill_name']):
            names[r['skill_id']].add(r['skill_name'])
    report['assist_single_kc_names']={'named_ids':len(names),
            'name_variants':collections.Counter(len(v) for v in names.values()),
            'examples':{c:sorted(names[c]) for c in ['1','13','15','67']}}
    data=json.loads((ROOT/'data/peiyou/questions.json').read_text())
    adj=collections.defaultdict(set); terminals=set(); nodes=set(); colors={}; cycles=[]
    for v in data.values():
        for route in v['concept_routes']:
            path=route.split('----'); terminals.add(path[-1]); nodes.update(path)
            for a,b in zip(path,path[1:]): adj[a].add(b)
    def visit(n):
        colors[n]=1
        for child in adj.get(n,()):
            if colors.get(child)==1: cycles.append((n,child))
            elif not colors.get(child): visit(child)
        colors[n]=2
    for n in nodes:
        if not colors.get(n): visit(n)
    report['peiyou_graph_check']={'cycle_back_edges':len(cycles),
                                'path_terminals_with_children':len(terminals&adj.keys())}
    # Update source identity when this optional check is run against earlier output.
    for item in report['source_identities']:
        if item['path']==str(Path(__file__).relative_to(ROOT)):
            item['sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['supplement_created_utc']=datetime.now(timezone.utc).isoformat()


def sequences(folder):
    result = {}
    q_variants = collections.defaultdict(set)
    uid_sets = []
    for name in ['train_valid_quelevel.csv', 'test_quelevel.csv']:
        lengths, uids, qs, cs = [], set(), set(), set()
        correct = expanded = multi = 0
        folds = collections.Counter()
        repeated = 0
        same_time = transitions = 0
        min_time = max_time = None
        for row in rows(folder/name):
            q = row['questions'].split(',')
            c = row['concepts'].split(',')
            r = row['responses'].split(',')
            assert len(q) == len(c) == len(r)
            assert set(r) <= {'0', '1'}
            if 'timestamps' in row:
                tt = [int(t) for t in row['timestamps'].split(',')]
                assert len(tt) == len(q)
                same_time += sum(a == b for a,b in zip(tt,tt[1:]))
                transitions += max(0,len(tt)-1)
                min_time = min(tt) if min_time is None else min(min_time,min(tt))
                max_time = max(tt) if max_time is None else max(max_time,max(tt))
            uids.add(row['uid']); qs.update(q); lengths.append(len(q))
            folds[row['fold']] += 1
            correct += sum(x == '1' for x in r)
            repeated += len(q)-len(set(q))
            for qi, ci in zip(q, c):
                ci = frozenset(ci.split('_'))
                cs.update(ci); q_variants[qi].add(ci)
                multi += len(ci)>1; expanded += len(ci)
        uid_sets.append(uids)
        result[name] = {'students': len(uids), 'rows': len(lengths), 'interactions': sum(lengths),
                        'questions': len(qs), 'concepts': len(cs), 'fold_students': folds,
                        'lengths': summary(lengths), 'correct_rate': correct/sum(lengths),
                        'multi_kc_interactions': multi, 'expanded_kc_interactions': expanded,
                        'timestamp_range': [min_time,max_time], 'adjacent_same_timestamp': same_time,
                        'within_student_transitions': transitions,
                        'repeat_question_occurrences_within_student': repeated}
    result['student_split_overlap'] = len(uid_sets[0] & uid_sets[1])
    result['question_mapping_variant_distribution'] = collections.Counter(len(v) for v in q_variants.values())
    result['union_question_kc'] = mapping_stats({q:set.union(*(set(c) for c in variants)) for q,variants in q_variants.items()})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': str(ROOT/'data')}
    inventory = []
    for p in sorted((ROOT/'data').rglob('*')):
        if p.is_file():
            item = {'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size}
            if p.suffix == '.csv':
                with p.open(encoding='utf-8-sig',newline='') as h:
                    item['columns'] = next(csv.reader(h))
            inventory.append(item)
    report['inventory'] = inventory
    report['sequences'] = {d: sequences(ROOT/'data'/d) for d in ['assist2009','nips_task34','peiyou']}
    print('sequence audit complete', flush=True)
    assist = ROOT/'data/assist2009/skill_builder_data_corrected_collapsed.csv'
    report['assist_raw'] = table(assist, ['answer_type','type','original','tutor_mode','first_action'],
                               ['user_id','problem_id','skill_id','skill_name','template_id'])
    names = collections.defaultdict(set)
    qcs = collections.defaultdict(set)
    variants = collections.defaultdict(set)
    valid = 0
    for row in rows(assist):
        if not all(present(row[k]) for k in ['user_id','problem_id','skill_id','correct','order_id']):
            continue
        valid += 1
        cc = frozenset(row['skill_id'].split('_'))
        qcs[row['problem_id']].update(cc); variants[row['problem_id']].add(cc)
        for c in cc:
            if present(row['skill_name']): names[c].add(row['skill_name'])
    report['assist_valid'] = {'rows': valid, 'mapping': mapping_stats(qcs),
                            'question_variant_distribution': collections.Counter(len(v) for v in variants.values()),
                            'kc_name_variant_distribution': collections.Counter(len(v) for v in names.values()),
                            'name_examples': [{'skill_id': c, 'row_skill_names': sorted(names[c])[:8]} for c in ['1','13','15','67','278'] if c in names]}
    print('ASSIST audit complete', flush=True)
    folder = ROOT/'data/nips_task34'
    subjects = {r['SubjectId']:r for r in rows(folder/'metadata/subject_metadata.csv')}
    report['nips_subjects'] = {'rows':len(subjects),'levels':collections.Counter(r['Level'] for r in subjects.values()),
                             'missing_parent_references': [r['SubjectId'] for r in subjects.values() if r['ParentId']!='NULL' and r['ParentId'] not in subjects]}
    for task in ['3_4','1_2']:
        qmeta = {r['QuestionId']: ast.literal_eval(r['SubjectId']) for r in rows(folder/f'metadata/question_metadata_task_{task}.csv')}
        leaf = {q:{str(c) for c in cc if subjects[str(c)]['Level']=='3'} for q,cc in qmeta.items()}
        report[f'nips_question_{task}'] = {'full_subjects':mapping_stats(qmeta),'level3':mapping_stats(leaf),
                                         'empty_level3_questions':sum(not cc for cc in leaf.values())}
    report['nips_primary_3_4'] = table(folder/'train_task_3_4.csv',['IsCorrect','CorrectAnswer','AnswerValue'],['QuestionId','UserId','AnswerId'])
    report['nips_answer_3_4'] = table(folder/'metadata/answer_metadata_task_3_4.csv',['Confidence'],['AnswerId','GroupId','QuizId','SchemeOfWorkId'])
    report['nips_student_3_4'] = table(folder/'metadata/student_metadata_task_3_4.csv',['Gender','PremiumPupil'],['UserId'])
    aids=set(); users=set(); correct_options=collections.defaultdict(set); inconsistent=0
    for r in rows(folder/'train_task_3_4.csv'):
        aids.add(r['AnswerId']); users.add(r['UserId']); correct_options[r['QuestionId']].add(r['CorrectAnswer'])
        inconsistent += (r['AnswerValue']==r['CorrectAnswer']) != (r['IsCorrect']=='1')
    joined=collections.Counter(); confidence=collections.Counter()
    for r in rows(folder/'metadata/answer_metadata_task_3_4.csv'):
        if r['AnswerId'] in aids:
            joined['matched_answers']+=1
            for k in r:
                if present(r[k]): joined[k]+=1
            if present(r['Confidence']): confidence[r['Confidence']]+=1
    students=collections.Counter()
    for r in rows(folder/'metadata/student_metadata_task_3_4.csv'):
        if r['UserId'] in users:
            for k in r:
                if present(r[k]): students[k]+=1
    report['nips_training_join']={'answer_nonempty':joined,'confidence':confidence,'student_nonempty':students,
                                  'correctness_option_mismatch':inconsistent,
                                  'questions_with_varying_correct_option':sum(len(v)>1 for v in correct_options.values())}
    # Question-level examples only, with no student data.
    examples = []
    for r in list(rows(folder/'metadata/question_metadata_task_3_4.csv'))[:3]:
        cc = ast.literal_eval(r['SubjectId'])
        examples.append({'question_id':r['QuestionId'],'subjects':[subjects[str(c)] for c in cc]})
    report['nips_question_examples'] = examples
    print('NIPS audit complete', flush=True)
    folder = ROOT/'data/peiyou'
    for filename in ['questions.json','map_questions.json']:
        data = json.loads((folder/filename).read_text())
        fields = collections.Counter(); types = collections.Counter()
        routes = set(); nodes = set(); edges = set(); depths = collections.Counter(); positions = collections.defaultdict(set)
        parents = collections.defaultdict(set); leaves = {}; tokens = set()
        lens = {'content': [], 'analysis': []}; payload = {}
        for q,v in data.items():
            types[v.get('type')] += 1
            for k,val in v.items():
                if (isinstance(val,(int,float)) or bool(val)): fields[k] += 1
            for key in lens:
                lens[key].append(len(v[key])); tokens.update(v[key])
            leaves[q] = set()
            for route in v['concept_routes']:
                routes.add(route); path = route.split('----'); nodes.update(path); depths[len(path)] += 1
                leaves[q].add(path[-1])
                for i,c in enumerate(path): positions[i].add(c)
                for a,b in zip(path,path[1:]): edges.add((a,b)); parents[b].add(a)
        keymap=json.loads((folder/'keyid2idx.json').read_text())
        training_q = set(keymap['questions'])
        payload.update({'questions':len(data),'nonempty_fields':fields,'types':types,'mapping':mapping_stats(leaves),
                        'route_count':len(routes),'nodes':len(nodes),'edges':len(edges),'path_depth_occurrences':depths,
                        'nodes_by_position':{k:len(v) for k,v in positions.items()},
                        'multiple_parent_nodes':sum(len(v)>1 for v in parents.values()),
                        'content_lengths':summary(lens['content']),'analysis_lengths':summary(lens['analysis']),
                        'all_content_analysis_integer_lists':all(isinstance(v[k],list) and all(type(t) is int for t in v[k]) for v in data.values() for k in lens),
                        'token_vocab_observed':len(tokens),'token_range':[min(tokens),max(tokens)],
                        'training_question_coverage':len(training_q & data.keys()),
                        'additional_questions_beyond_training_map':len(data.keys()-training_q),
                        'examples':[{'question_id':q,'type':v['type'],'content_first_16':v['content'][:16],'routes':v['concept_routes']} for q,v in list(data.items())[:3]]})
        report['peiyou_'+filename] = payload
    p=json.loads((folder/'questions.json').read_text()); m=json.loads((folder/'map_questions.json').read_text())
    common=p.keys()&m.keys()
    report['peiyou_metadata_comparison']={'common_question_keys':len(common),
            'same_payload_at_same_key':sum(p[q]==m[q] for q in common),
            'same_content_at_same_key':sum(p[q]['content']==m[q]['content'] for q in common),
            'same_routes_at_same_key':sum(p[q]['concept_routes']==m[q]['concept_routes'] for q in common)}
    report['peiyou_raw'] = table(folder/'grade3_students_b_200.csv',['ans_state','label'],['stu_id','que_id'])
    # Verify exact q->KC alignment, rather than inferring it from matching ID counts.
    for d in ['assist2009','nips_task34','peiyou']:
        folder = ROOT/'data'/d
        keymap=json.loads((folder/'keyid2idx.json').read_text())
        if d=='assist2009': rawmap = qcs
        elif d=='nips_task34':
            rawmap={r['QuestionId']:{str(c) for c in ast.literal_eval(r['SubjectId']) if subjects[str(c)]['Level']=='3'} for r in rows(folder/'metadata/question_metadata_task_3_4.csv')}
        else:
            rawmap={q:{route.split('----')[-1] for route in v['concept_routes']} for q,v in json.loads((folder/'questions.json').read_text()).items()}
        expected={str(keymap['questions'][q]):{str(keymap['concepts'][c]) for c in cc} for q,cc in rawmap.items() if q in keymap['questions']}
        mismatch=0; checks=0
        for name in ['train_valid_quelevel.csv','test_quelevel.csv']:
            for r in rows(folder/name):
                for q,c in zip(r['questions'].split(','),r['concepts'].split(',')):
                    checks+=1; mismatch+=set(c.split('_')) != expected[q]
        report['sequences'][d]['raw_union_mapping_alignment']={'checks':checks,'mismatched_interactions':mismatch}
    identities=[]
    for p in [Path(__file__),ROOT/'configs/data_config.json',*sorted((ROOT/'pykt/preprocess').glob('*.py')),
              *[ROOT/'data'/d/'keyid2idx.json' for d in ['assist2009','nips_task34','peiyou']]]:
        identities.append({'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    report['source_identities']=identities
    supplement(report)
    target=OUT/'audit.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(target,flush=True)


if __name__ == '__main__':
    if sys.argv[1:]==['--supplement']:
        target=OUT/'audit.json'
        report=json.loads(target.read_text())
        supplement(report)
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(target)
    elif sys.argv[1:]:
        raise SystemExit('Usage: audit_dataset_information.py [--supplement]')
    else:
        main()
