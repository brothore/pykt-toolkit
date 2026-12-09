import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot
from sklearn import metrics
from pykt.config import que_type_models,needs_uid_models,hasearly
from ..datasets.lpkt_utils import generate_time2idx
import pandas as pd
import csv
from pykt.models.long_dkt import StudentHiddenStateManager
import asyncio
device = "cpu" if not torch.cuda.is_available() else "cuda"
import os
from datetime import datetime
import ast
import threading
import queue
current_time = datetime.now().strftime('%m_%d')
class AsyncWriter:
    def __init__(self, save_path):
        self.save_path = save_path
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._write_loop)
        self.stop_signal = object()  # 哨兵对象
        self.fout = None
        
    def start(self):
        self.fout = open(self.save_path, "w", encoding="utf8")
        # 写入表头
        header = "orirow\tqidx\tlate_trues\tlate_mean\tquestions\tconcepts\n"
        self.fout.write(header)
        self.thread.start()
        
    def write(self, result_str):
        """主线程调用此方法，几乎瞬间完成"""
        self.queue.put(result_str)
        
    def _write_loop(self):
        """子线程在后台运行（批量 flush）"""
        BATCH = 1024
        buf = []
        while True:
            item = self.queue.get()
            if item is self.stop_signal:
                if buf and self.fout:
                    self.fout.write("\n".join(buf) + "\n")
                    buf.clear()
                self.queue.task_done()
                break
            buf.append(item)
            self.queue.task_done()
            if len(buf) >= BATCH:
                if self.fout:
                    self.fout.write("\n".join(buf) + "\n")
                buf.clear()
            
    def close(self):
        """等待所有写入完成并关闭"""
        self.queue.put(self.stop_signal)
        self.thread.join() # 等待子线程结束
        if self.fout:
            self.fout.close()
def safe_roc_auc(y_true, y_score, dummy_score_strategy='mean'):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if len(y_true) != len(y_score):
        n = min(len(y_true), len(y_score))
        print(f"[safe_roc_auc] length mismatch: y_true={len(y_true)}, y_score={len(y_score)}; truncating to {n}")
        y_true = y_true[:n]
        y_score = y_score[:n]

    if len(y_true) == 0:
        print("[safe_roc_auc] empty input, returning -1")
        return -1.0

    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        label = int(unique_labels[0])
        dummy_label = 1 - label
        if dummy_score_strategy == 'mean':
            dummy_score = float(np.mean(y_score))
        elif dummy_score_strategy == 'min':
            dummy_score = float(np.min(y_score))
        elif dummy_score_strategy == 'max':
            dummy_score = float(np.max(y_score))
        else:
            raise ValueError(f"Invalid dummy_score_strategy: {dummy_score_strategy}")
        print(f"[safe_roc_auc] only one class ({label}) in y_true; appending dummy point (label={dummy_label}, score={dummy_score:.4f})")
        y_true = np.append(y_true, dummy_label)
        y_score = np.append(y_score, dummy_score)

    return metrics.roc_auc_score(y_true=y_true, y_score=y_score)

def process_results_to_df(result_string):
    """
    接收 save_cur_predict_result 返回的字符串，并将其处理为 Pandas DataFrame。

    参数：
    result_string (str): 由 save_cur_predict_result 函数返回的字符串，每行是一个序列的结果列表。

    返回：
    pd.DataFrame: 包含所有序列结果的 Pandas DataFrame。
    """
    if not result_string:
        return pd.DataFrame()

    # 将字符串按行分割，每一行代表一个序列的结果
    result_lines = result_string.strip().split('\n')
    
    # 解析每一行的字符串，将其转换为 Python 列表
    parsed_results = [ast.literal_eval(line) for line in result_lines]

    # 定义 DataFrame 的列名
    columns = ['qs', 'rs', 'ds', 'ts', 'ps', 'prelabels', 'auc', 'acc']
    
    # 使用解析后的列表创建一个 DataFrame
    df = pd.DataFrame(parsed_results, columns=columns)
    
    return df

# def process_results_to_df(result_string):
#     """
#     接收 save_cur_predict_result 返回的字符串，并将其处理为 Pandas DataFrame。

#     参数：
#     result_string (str): 由 save_cur_predict_result 函数返回的字符串，每行是一个序列的结果列表。

#     返回：
#     pd.DataFrame: 包含所有序列结果的 Pandas DataFrame。
#     """
#     if not result_string:
#         print("[DEBUG] result_string is empty, returning empty DataFrame")
#         return pd.DataFrame()

#     # 将字符串按行分割，每一行代表一个序列的结果
#     result_lines = result_string.strip().split('\n')
#     print(f"[DEBUG] Number of result lines: {len(result_lines)}")
    
#     # 解析每一行的字符串，将其转换为 Python 列表
#     parsed_results = []
#     for i, line in enumerate(result_lines):
#         print(f"[DEBUG] Processing line {i}: {line}")
#         try:
#             parsed_result = ast.literal_eval(line)
#             if not isinstance(parsed_result, list):
#                 print(f"[ERROR] Line {i} parsed to {type(parsed_result)}, expected list: {line}")
#                 continue
#             parsed_results.append(parsed_result)
#         except (ValueError, SyntaxError) as e:
#             print(f"[ERROR] Failed to parse line {i}: {line}, Error: {str(e)}")
#             continue

#     if not parsed_results:
#         print("[WARNING] No valid parsed results, returning empty DataFrame")
#         return pd.DataFrame()

#     # 定义 DataFrame 的列名
#     columns = ['qs', 'rs', 'ds', 'ts', 'ps', 'prelabels', 'auc', 'acc']
    
#     # 使用解析后的列表创建一个 DataFrame
#     try:
#         df = pd.DataFrame(parsed_results, columns=columns)
#         print(f"[DEBUG] Created DataFrame with shape: {df.shape}")
#         return df
#     except ValueError as e:
#         print(f"[ERROR] Failed to create DataFrame: {str(e)}")
#         print(f"[DEBUG] Parsed results: {parsed_results}")
#         return pd.DataFrame()

# def save_cur_predict_result(dres, q, r, d, t, m, sm, p):
#     # dres, q, r, qshft, rshft, m, sm, y
#     results = []
#     for i in range(0, t.shape[0]):
#         cps = torch.masked_select(p[i], sm[i]).detach().cpu()
#         cts = torch.masked_select(t[i], sm[i]).detach().cpu()
    
#         cqs = torch.masked_select(q[i], m[i]).detach().cpu()
#         crs = torch.masked_select(r[i], m[i]).detach().cpu()

#         cds = torch.masked_select(d[i], sm[i]).detach().cpu()

#         qs, rs, ts, ps, ds = [], [], [], [], []
#         for cq, cr in zip(cqs.int(), crs.int()):
#             qs.append(cq.item())
#             rs.append(cr.item())
#         for ct, cp, cd in zip(cts.int(), cps, cds.int()):
#             ts.append(ct.item())
#             ps.append(cp.item())
#             ds.append(cd.item())
#         try:
#             auc = safe_roc_auc(
#                 y_true=np.array(ts), y_score=np.array(ps)
#             )
            
#         except Exception as e:
#             # print(e)
#             auc = -1
#         prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
#         acc = metrics.accuracy_score(ts, prelabels)
#         dres[len(dres)] = [qs, rs, ds, ts, ps, prelabels, auc, acc]
#         results.append(str([qs, rs, ds, ts, ps, prelabels, auc, acc]))
#     return "\n".join(results)


# def save_cur_predict_result(dres, q, r, d, t, m, sm, p):
#     # dres, q, r, qshft, rshft, m, sm, y  # Note: parameters renamed to match call, but q is c, d is cshft, t is rshft

#     results = []  # Now this will be list of dicts instead of str

#     for i in range(0, t.shape[0]):

#         cps = torch.masked_select(p[i], sm[i]).detach().cpu()

#         cts = torch.masked_select(t[i], sm[i]).detach().cpu()

#         cqs = torch.masked_select(q[i], m[i]).detach().cpu()

#         crs = torch.masked_select(r[i], m[i]).detach().cpu()

#         cds = torch.masked_select(d[i], sm[i]).detach().cpu()

#         qs, rs, ts, ps, ds = [], [], [], [], []

#         for cq, cr in zip(cqs.int(), crs.int()):

#             qs.append(cq.item())

#             rs.append(cr.item())

#         for ct, cp, cd in zip(cts.int(), cps, cds.int()):

#             ts.append(ct.item())

#             ps.append(cp.item())

#             ds.append(cd.item())

#         try:

#             auc = metrics.roc_auc_score(

#                 y_true=np.array(ts), y_score=np.array(ps)

#             )

#         except Exception as e:

#             # print(e)

#             auc = -1

#         prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)

#         acc = metrics.accuracy_score(ts, prelabels)

#         dres[len(dres)] = [qs, rs, ds, ts, ps, prelabels, auc, acc]

#         # Append dict instead of str
#         results.append({
#             'qs': qs,
#             'rs': rs,
#             'ds': ds,
#             'ts': ts,
#             'ps': ps,
#             'prelabels': prelabels,
#             'auc': auc,
#             'acc': acc
#         })

#     return results

# def save_cur_predict_result(dres, q, r, d, t, m, sm, p, uids):
#     # dres, q, r, qshft, rshft, m, sm, y, uids
#     results = []
#     for i in range(0, t.shape[0]):
#         cps = torch.masked_select(p[i], sm[i]).detach().cpu()
#         cts = torch.masked_select(t[i], sm[i]).detach().cpu()
    
#         cqs = torch.masked_select(q[i], m[i]).detach().cpu()
#         crs = torch.masked_select(r[i], m[i]).detach().cpu()

#         cds = torch.masked_select(d[i], sm[i]).detach().cpu()

#         # 获取当前样本的uid
#         current_uid = uids[i].item() if hasattr(uids[i], 'item') else uids[i]

#         qs, rs, ts, ps, ds = [], [], [], [], []
#         for cq, cr in zip(cqs.int(), crs.int()):
#             qs.append(cq.item())
#             rs.append(cr.item())
#         for ct, cp, cd in zip(cts.int(), cps, cds.int()):
#             ts.append(ct.item())
#             ps.append(cp.item())
#             ds.append(cd.item())
#         try:
#             auc = safe_roc_auc(
#                 y_true=np.array(ts), y_score=np.array(ps)
#             )
            
#         except Exception as e:
#             # print(e)
#             auc = -1
#         prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
#         acc = metrics.accuracy_score(ts, prelabels)
#         dres[len(dres)] = [current_uid, qs, rs, ds, ts, ps, prelabels, auc, acc]
#         results.append(str([current_uid, qs, rs, ds, ts, ps, prelabels, auc, acc]))
#     return "\n".join(results)
# def save_cur_predict_result(dres, c,q, r, cshft,qshft, t, m, sm, p, uids):
#     # dres, q, r, qshft, rshft, m, sm, y, uids
#     results = []
#     for i in range(0, t.shape[0]):
#         cps = torch.masked_select(p[i], sm[i]).detach().cpu()
#         cts = torch.masked_select(t[i], sm[i]).detach().cpu()

#         # 获取当前样本的uid
#         current_uid = uids[i].item() if hasattr(uids[i], 'item') else uids[i]
        
#         # 遍历每个时间步
#         for time_step, (ct, cp) in enumerate(zip(cts.int(), cps)):
#             true_val = ct.item()
#             predict_val = cp.item()
            
#             # 为每个时间步生成一行数据
#             # 格式: uid, true, predict, qidx
#             result_line = f"{current_uid}\t{time_step}\t{true_val}\t{predict_val}"
#             results.append(result_line)
            
#             # # 同时更新dres字典（如果需要的话）
#             # # 这里我们按(uid, qidx)作为key来存储
#             # key = (current_uid, time_step)
#             # dres[key] = [current_uid, true_val, predict_val, time_step]
    
#     return "\n".join(results)

# def save_cur_predict_result(dres, c,q, r, cshft,qshft, t, m, sm, p, uids):
#     # dres, q, r, qshft, rshft, m, sm, y, uids
#     results = []
#     for i in range(0, t.shape[0]): # 遍历 batch中的每个样本
#         # 使用掩码(sm)来选择有效的数据点
#         cps = torch.masked_select(p[i], sm[i]).detach().cpu()
#         cts = torch.masked_select(t[i], sm[i]).detach().cpu()
        
#         # --- 新增 ---
#         # 按照cpt的方式，同样处理 cshft 和 qshft
#         # ccs = concepts shift (我假设 cshft 对应 concepts)
#         # cqs = questions shift (我假设 qshft 对应 questions)
#         ccs = torch.masked_select(cshft[i], sm[i]).detach().cpu() 
#         cqs = torch.masked_select(qshft[i], sm[i]).detach().cpu()
#         # --- 结束 ---

#         # 获取当前样本的uid
#         current_uid = uids[i].item() if hasattr(uids[i], 'item') else uids[i]
        
#         # 遍历该样本的每个有效时间步
#         # 将 cqs 和 ccs 也加入到zip中
#         # (ct: true, cp: predict, cq: question, cc: concept)
#         for time_step, (ct, cp, cq, cc) in enumerate(zip(cts.int(), cps, cqs.int(), ccs.int())):
#             true_val = ct.item()
#             predict_val = cp.item()
            
#             # --- 新增 ---
#             # 获取 question 和 concept 的值
#             qshft_val = cq.item()
#             cshft_val = cc.item()
#             # --- 结束 ---
            
#             # 为每个时间步生成一行数据
#             # 格式: uid, time_step, true, predict, question, concept
#             # --- 修改 ---
#             # 在 result_line 中添加 qshft_val 和 cshft_val
#             result_line = f"{current_uid}\t{time_step+1}\t{true_val}\t{predict_val}\t{qshft_val}\t{cshft_val}"
#             results.append(result_line)
            
#             # # 同时更新dres字典（如果需要的话）
#             # # 这里我们按(uid, qidx)作为key来存储
#             # # 注意：如果取消注释，也应该更新这里
#             # key = (current_uid, time_step)
#             # dres[key] = [current_uid, true_val, predict_val, time_step, qshft_val, cshft_val]
    
#     return "\n".join(results)

# --- 修改：增加 student_time_step_tracker 参数 ---
def save_cur_predict_result(dres, c, q, r, cshft, qshft, t, m, sm, p, uids, student_time_step_tracker):
    """
    保存当前预测结果。
    ... (文档字符串不变) ...
    """
    results = []
    for i in range(0, t.shape[0]): # 遍历 batch中的每个样本
        # 1. 获取有效的 p (predictions) 和 t (targets)
        cps = torch.masked_select(p[i], sm[i]).detach().cpu()
        cts = torch.masked_select(t[i], sm[i]).detach().cpu()

        # 2. 处理 qshft (形状: (num_valid_steps,))
        cqs = torch.masked_select(qshft[i], sm[i]).detach().cpu()

        # 3. 处理 cshft (形状可能为 (num_valid_steps, num_concepts) 或 (num_valid_steps,))
        #    cshft[i] 的形状是 (seq_len-1, ...)
        #    sm[i] 的形状是 (seq_len-1,)
        #    ccs 的形状是 (num_valid_steps, ...)
        ccs = cshft[i][sm[i]].detach().cpu()

        # 获取当前样本的uid
        current_uid = uids[i].item() if hasattr(uids[i], 'item') else uids[i]

        # --- 新增：获取该学生的全局起始时间步 ---
        global_time_step_offset = student_time_step_tracker.get(current_uid, 0)
        # --- 结束新增 ---

        # 4. 遍历该样本的每个有效时间步
        # ... (zip 循环) ...
        for time_step, (ct, cp, cq, cc_list_tensor) in enumerate(zip(cts.int(), cps, cqs.int(), ccs.int())):
            true_val = ct.item()
            predict_val = cp.item()

            # ... (中间的 cshft 和 qshft 过滤逻辑不变) ...

            # --- 关键修改: 过滤 -1 ---
            qshft_val_single = cq.item()
            cshft_val_list_raw = cc_list_tensor.tolist() # <--- 这里可能是 list 或 int

            # ++++++ 修复开始 ++++++
            if isinstance(cshft_val_list_raw, list):
                # 情况1: KTQueDataset (多知识点), cshft_val_list_raw 是 [23, 45, -1]
                valid_cshft_list = [v for v in cshft_val_list_raw if v != -1]
            else:
                # 情况2: KTDataset (单知识点), cshft_val_list_raw 是 23
                if cshft_val_list_raw != -1:
                    valid_cshft_list = [cshft_val_list_raw] # 包装成列表
                else:
                    valid_cshft_list = [] # 如果这个单知识点是-1, 则为空

            num_valid_concepts = len(valid_cshft_list)
            # ++++++ 修复结束 ++++++

            cshft_val_str = ",".join(map(str, reversed(valid_cshft_list)))
            qshft_val_list_expanded = [qshft_val_single] * num_valid_concepts
            qshft_val_str = ",".join(map(str, qshft_val_list_expanded))
            # --- 结束 ---

            # --- 修改：使用全局时间步 ---
            current_global_time_step = global_time_step_offset + time_step + 1
            result_line = f"{current_uid}\t{current_global_time_step}\t{true_val}\t{predict_val}\t{qshft_val_str}\t{cshft_val_str}"
            # --- 结束修改 ---

            results.append(result_line)

            # # dres 的处理 (如果需要)
            # ...

        # --- 新增：在内层循环结束后，更新该学生的全局时间步计数器 ---
        num_valid_steps_in_batch = cts.shape[0]
        student_time_step_tracker[current_uid] = global_time_step_offset + num_valid_steps_in_batch
        # --- 结束新增 ---

    return "\n".join(results)


def evaluate(model, test_loader, model_name, rel=None, save_path=""):
    eval_student_state_manager = None
    if model_name == "long_dkt":
        from pykt.models.long_dkt import StudentHiddenStateManager
        hidden_size = getattr(model, 'emb_size', 256)
        num_layers = getattr(model, 'num_layers', 1)
        
        
        eval_student_state_manager = StudentHiddenStateManager(
            data_config_path="../configs/data_config.json",
            hidden_size=hidden_size,
            num_layers=num_layers,
            mode="eval"  # 标记为评估模式，确保与训练模式分离
        )
    writer = None
    if save_path != "":
        writer = AsyncWriter(save_path)
        writer.start()
        # fout = open(save_path, "w", encoding="utf8")
        # # 写入表头
        # header = "orirow\tqidx\tlate_trues\tlate_mean\tquestions\tconcepts\n"
        # fout.write(header)
    student_time_step_tracker = {}
    with torch.no_grad():
        y_trues = []
        y_scores = []
        dres = dict()
        test_mini_index = 0
        for data in test_loader:
            
            # if model_name in ["dkt_forget", "lpkt"]:
            #     q, c, r, qshft, cshft, rshft, m, sm, d, dshft = data
            if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
                dcur, dgaps = data
            else:
                dcur = data
            if model_name in ["dimkt"]:
                q, c, r, sd,qd = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"], dcur["sdseqs"],dcur["qdseqs"]
                qshft, cshft, rshft, sdshft,qdshft = dcur["shft_qseqs"], dcur["shft_cseqs"], dcur["shft_rseqs"], dcur["shft_sdseqs"],dcur["shft_qdseqs"]
                sd, qd, sdshft, qdshft = sd.to(device), qd.to(device), sdshft.to(device), qdshft.to(device)
            else:
                q, c, r = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"] 
                qshft, cshft, rshft= dcur["shft_qseqs"], dcur["shft_cseqs"], dcur["shft_rseqs"]
            if "uid" in dcur:
                uids = dcur["uid"]
            else:
                # 如果数据集中没有uid，创建默认值
                uids = torch.tensor([-1] * q.shape[0]).to(device)
            m, sm = dcur["masks"], dcur["smasks"]
            q, c, r, qshft, cshft, rshft, m, sm = q.to(device), c.to(device), r.to(device), qshft.to(device), cshft.to(device), rshft.to(device), m.to(device), sm.to(device)
            if model.model_name in que_type_models and model_name not in ["lpkt", "rkt", "promptkt", "unikt"]:
                model.model.eval()
            elif model_name not in ["llm", "mpllm"]:
                model.eval()
            cb,cbshft = c,cshft
            # print(f"before y: {y.shape}")
            cq = torch.cat((q[:,0:1], qshft), dim=1)
            cc = torch.cat((c[:,0:1], cshft), dim=1)
            cr = torch.cat((r[:,0:1], rshft), dim=1)
            if model_name in ["atdkt"]:
                '''
                y = model(dcur) 
                import pickle
                with open(f"{test_mini_index}_result.pkl",'wb') as f:
                    data = {"y":y,"cshft":cshft,"num_c":model.num_c,"rshft":rshft,"qshft":qshft,"sm":sm}
                    pickle.dump(data,f)
                '''
                y = model(dcur)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["rkt"]:
                y, attn = model(dcur, rel)
                y = y[:,1:]
                if q.numel() > 0:
                    c,cshft = q,qshft   #question level 
            elif model_name in ["bakt_time", "dbakt"]:
                y = model(dcur, dgaps)
                y = y[:,1:]
            elif model_name in ["simplekt","stablekt", "sparsekt", "cskt", "ukt", "hcgkt"]:
                y = model(dcur)
                y = y[:,1:]
            elif model_name in ["abqr"]:
                y = model(dcur)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["rekt"]:
                y = model(dcur)
            elif model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "mult_dataset_dkt", "mamba_dkt"]:
                
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "long_dkt":
                uids = dcur["uid"].to(device)
                if eval_student_state_manager is not None:
                    # 获取当前批次学生的隐藏状态
                    initial_states = eval_student_state_manager.get_student_states(uids)
                    
                    # 调用模型时传入初始隐藏状态
                    y, final_states = model(c.long(), r.long(), initial_states)
                    
                    # 更新学生的隐藏状态
                    eval_student_state_manager.update_student_states(uids, final_states[0], final_states[1])
                else:
                    # 如果没有状态管理器，使用原来的方式
                    y = model(c.long(), r.long())
                
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["balance_dkt"]:
        
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkt_forget"]:
                y = model(c.long(), r.long(), dgaps)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkvmn","deep_irt", "skvmn","deep_irt"]:
                y = model(cc.long(), cr.long())
                y = y[:,1:]
            elif model_name in ["kqn", "sakt"]:
                y = model(c.long(), r.long(), cshft.long())
            elif model_name == "saint":
                y = model(cq.long(), cc.long(), r.long())
                y = y[:, 1:]
            elif model_name in ["akt","akt_moe","extrakt","folibikt", "robustkt", "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx", "lefokt_akt", "fluckt",   "Transformer_template", "balance_akt", "qwen", "multi_dataset_akt"]:                                
                y, reg_loss = model(cc.long(), cr.long(), cq.long())
                y = y[:,1:]
            elif model_name in ["TransformerKT"]:                                
                y = model(cc.long(), cr.long(), cq.long())
                y = y[:,1:]
            elif model_name in ["llm", "mpllm"]:
                batch_q_data = cc.long()
                batch_pid_data = cq.long()
                batch_target_data = cr.long()
                predictions = asyncio.run(model.forward(batch_q_data, batch_pid_data, batch_target_data))
                y = torch.from_numpy(predictions).float().to(device)
                y = y  
                print(f"[DEBUG] 正在进行前向传播")
            elif model_name in ["dtransformer"]:
                output, *_ = model.predict(cc.long(), cr.long(), cq.long())
                sg = nn.Sigmoid()
                y = sg(output)
                y = y[:,1:]
            elif model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"]:
                y, _ = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "gkt":
                y = model(cc.long(), cr.long())
            elif model_name == "lpkt":
                # cat = torch.cat((d["at_seqs"][:,0:1], dshft["at_seqs"]), dim=1).to(device)
                cit = torch.cat((dcur["itseqs"][:,0:1], dcur["shft_itseqs"]), dim=1)
                y = model(cq.long(), cr.long(), cit.long())
                y = y[:,1:]
                c,cshft = q,qshft#question level 
            elif model_name in ["hawkes", "hawkes_lstm", "hawkes_mamba", "mamba_hawkes_dkt"]:
                ct = torch.cat((dcur["tseqs"][:,0:1], dcur["shft_tseqs"]), dim=1)
                # csm = torch.cat((dcur["smasks"][:,0:1], dcur["smasks"]), dim=1)
                y = model(cc.long(), cq.long(), ct.long(), cr.long())#, csm.long())
                y = y[:, 1:]
            elif model_name in que_type_models and model_name not in ["lpkt", "promptkt"]:
                # print(f"now evaluate model and save_path {save_path}")
                y = model.predict_one_step(data)
                c,cshft = q,qshft#question level 
            elif model_name in ["promptkt"]:
                y = model(dcur)
                y = y[:, 1:]
                if q.size(1) != 0:
                    c, cshft = q, qshft  # question level
            elif model_name == "dimkt":
                y = model(q.long(),c.long(),sd.long(),qd.long(),r.long(),qshft.long(),cshft.long(),sdshft.long(),qdshft.long())
            # print(f"after y: {y.shape}")
            # save predict result
            # if save_path != "":
            #     # print(f"save_path:{save_path}")
            #     # print(f"qshft.shape{qshft.shape}")
            #     # print(f"cshft.shape{cbshft.shape}")
            #     # print(cbshft)
            #     result = save_cur_predict_result(dres, cb,q, r, cbshft,qshft, rshft, m, sm, y, uids, student_time_step_tracker)
            #     # print("got result:{result}")
            #     fout.write(result+"\n")
            if writer is not None:
                # 生成结果字符串 (这是纯 CPU 字符串操作，依然会消耗一点 CPU，但不会阻塞 GPU 等 I/O)
                # 注意：传入的数据必须已经转回 CPU 或者是普通 python 变量
                result_str = save_cur_predict_result(dres, cb,q, r, cbshft,qshft, rshft, m, sm, y, uids, student_time_step_tracker) 
                
                # 2. 扔进队列，瞬间返回
                writer.write(result_str)
            if model_name not in ["llm", "mpllm"]:
                y = torch.masked_select(y, sm).detach().to("cpu")
            # print(f"pred_results:{y}")  
            t = torch.masked_select(rshft, sm).detach().to("cpu")



            # y_trues.append(t.numpy())
            # y_scores.append(y.numpy())
            y_trues.append(t)
            y_scores.append(y)
            test_mini_index+=1
        # ts = np.concatenate(y_trues, axis=0)
        if writer is not None:
            writer.close()
        # ps = np.concatenate(y_scores, axis=0)
        ps = torch.cat(y_scores).numpy() 
        ts = torch.cat(y_trues).numpy()
        # print(f"ts.shape: {ts.shape}, ps.shape: {ps.shape}")
        auc = safe_roc_auc(y_true=ts, y_score=ps)

        prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
        acc = metrics.accuracy_score(ts, prelabels)
    # if save_path != "":
    #     pd.to_pickle(dres, save_path+".pkl")
    return auc, acc

def save_question_res(dres, fout, early=False):
    # print(f"dres: {dres.keys()}")
    # qidxs, late_trues, late_mean, late_vote, late_all, early_trues, early_preds
    for i in range(0, len(dres["qidxs"])):
        row, qidx, qs, cs, lt, lm, lv, la = dres["row"][i], dres["qidxs"][i], dres["questions"][i], dres["concepts"][i], \
            dres["late_trues"][i], dres["late_mean"][i], dres["late_vote"][i], dres["late_all"][i]
        conceptps = dres["concept_preds"][i]
        curres = [row, qidx, qs, cs, conceptps, lt, lm, lv, la]
        if early:
            et, ep = dres["early_trues"][i], dres["early_preds"][i]
            curres = curres + [et, ep]
        curstr = "\t".join([str(round(s, 4)) if type(s) == type(0.1) or type(s) == np.float32 else str(s) for s in curres])
        fout.write(curstr + "\n")

def concat_batches(all_batches_results):
    """
    Concatenates a list of DataFrames, joining non-auc/acc columns end-to-end and keeping first row's auc/acc.
    For columns containing lists, concatenates the list elements into a single list.
    
    Args:
        all_batches_results (list): List of pandas DataFrames with consistent columns.
        
    Returns:
        pd.DataFrame: A single-row DataFrame with concatenated columns (except auc/acc) and first row's auc/acc.
    """
    # 合并所有DataFrame
    results_df = pd.concat(all_batches_results, ignore_index=True)
    
    # 获取所有列名
    columns = results_df.columns
    
    # 创建新的字典来存储结果
    new_results = {}
    
    # 处理auc和acc，只取第一行的值
    for col in ['auc', 'acc']:
        if col in columns:
            new_results[col] = results_df[col].iloc[0]
    
    # 处理其他列
    for col in columns:
        if col not in ['auc', 'acc']:
            # 检查列是否包含列表
            if results_df[col].apply(lambda x: isinstance(x, list)).all():
                # 将所有行的列表展平并拼接成一个列表
                new_results[col] = [item for sublist in results_df[col] for item in sublist]
            else:
                # 非列表类型，按原样转换为字符串并拼接
                new_results[col] = ''.join(results_df[col].astype(str))
    
    # 返回单行DataFrame
    return pd.DataFrame([new_results])
def evaluate_return_results(model, test_loader, model_name, rel=None, save_path=""):
    eval_student_state_manager = None
    all_batches_results = []
    if model_name == "long_dkt":
        from pykt.models.long_dkt import StudentHiddenStateManager
        hidden_size = getattr(model, 'emb_size', 256)
        num_layers = getattr(model, 'num_layers', 1)
        
        
        eval_student_state_manager = StudentHiddenStateManager(
            data_config_path="../configs/data_config.json",
            hidden_size=hidden_size,
            num_layers=num_layers,
            mode="eval"  # 标记为评估模式，确保与训练模式分离
        )
    # if save_path != "":
    #     fout = open(save_path, "w", encoding="utf8")
    with torch.no_grad():
        y_trues = []
        y_scores = []
        returned_y_trues = []
        returned_y_scores = []
        dres = dict()
        test_mini_index = 0
        for data in test_loader:
            # if model_name in ["dkt_forget", "lpkt"]:
            #     q, c, r, qshft, cshft, rshft, m, sm, d, dshft = data
            if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
                dcur, dgaps = data
            else:
                dcur = data
            if model_name in ["dimkt"]:
                q, c, r, sd,qd = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"], dcur["sdseqs"],dcur["qdseqs"]
                qshft, cshft, rshft, sdshft,qdshft = dcur["shft_qseqs"], dcur["shft_cseqs"], dcur["shft_rseqs"], dcur["shft_sdseqs"],dcur["shft_qdseqs"]
                sd, qd, sdshft, qdshft = sd.to(device), qd.to(device), sdshft.to(device), qdshft.to(device)
            else:
                q, c, r = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"] 
                qshft, cshft, rshft= dcur["shft_qseqs"], dcur["shft_cseqs"], dcur["shft_rseqs"]
            m, sm = dcur["masks"], dcur["smasks"]
            # q, c, r, qshft, cshft, rshft, m, sm = q.to(device), c.to(device), r.to(device), qshft.to(device), cshft.to(device), rshft.to(device), m.to(device), sm.to(device)
            q = q.to(device)
            c = c.to(device)
            r = r.to(device)
            qshft = qshft.to(device)
            cshft = cshft.to(device)
            rshft = rshft.to(device)
            m = m.to(device)
            sm = sm.to(device)
            if model.model_name in que_type_models and model_name not in ["lpkt", "rkt", "promptkt", "unikt"]:
                model.model.eval()
            elif model_name not in ["llm", "mpllm"]:
                model.eval()

            # print(f"before y: {y.shape}")
            cq = torch.cat((q[:,0:1], qshft), dim=1)
            cc = torch.cat((c[:,0:1], cshft), dim=1)
            cr = torch.cat((r[:,0:1], rshft), dim=1)
            if model_name in ["atdkt"]:
                '''
                y = model(dcur) 
                import pickle
                with open(f"{test_mini_index}_result.pkl",'wb') as f:
                    data = {"y":y,"cshft":cshft,"num_c":model.num_c,"rshft":rshft,"qshft":qshft,"sm":sm}
                    pickle.dump(data,f)
                '''
                y = model(dcur)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["rkt"]:
                y, attn = model(dcur, rel)
                y = y[:,1:]
                if q.numel() > 0:
                    c,cshft = q,qshft   #question level 
            elif model_name in ["bakt_time", "dbakt"]:
                y = model(dcur, dgaps)
                y = y[:,1:]
            elif model_name in ["simplekt","stablekt", "sparsekt", "cskt", "ukt", "hcgkt"]:
                y = model(dcur)
                y = y[:,1:]
            elif model_name in ["abqr"]:
                y = model(dcur)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["rekt"]:
                y = model(dcur)
            elif model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "mult_dataset_dkt", "mamba_dkt"]:
                
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "long_dkt":
                uids = dcur["uid"].to(device)
                if eval_student_state_manager is not None:
                    # 获取当前批次学生的隐藏状态
                    initial_states = eval_student_state_manager.get_student_states(uids)
                    
                    # 调用模型时传入初始隐藏状态
                    y, final_states = model(c.long(), r.long(), initial_states)
                    
                    # 更新学生的隐藏状态
                    eval_student_state_manager.update_student_states(uids, final_states[0], final_states[1])
                else:
                    # 如果没有状态管理器，使用原来的方式
                    y = model(c.long(), r.long())
                
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["balance_dkt"]:
        
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkt_forget"]:
                y = model(c.long(), r.long(), dgaps)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkvmn","deep_irt", "skvmn","deep_irt"]:
                y = model(cc.long(), cr.long())
                y = y[:,1:]
            elif model_name in ["kqn", "sakt"]:
                y = model(c.long(), r.long(), cshft.long())
            elif model_name == "saint":
                y = model(cq.long(), cc.long(), r.long())
                y = y[:, 1:]
            elif model_name in ["akt","akt_moe","extrakt","folibikt", "robustkt", "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx", "lefokt_akt", "fluckt",   "Transformer_template", "balance_akt", "qwen", "multi_dataset_akt"]:                                
                y, reg_loss = model(cc.long(), cr.long(), cq.long())
                y = y[:,1:]
            elif model_name in ["TransformerKT"]:                                
                y = model(cc.long(), cr.long(), cq.long())
                y = y[:,1:]
            elif model_name in ["llm", "mpllm"]:
                batch_q_data = cc.long()
                batch_pid_data = cq.long()
                batch_target_data = cr.long()
                predictions = asyncio.run(model.forward(batch_q_data, batch_pid_data, batch_target_data))
                y = torch.from_numpy(predictions).float().to(device)
                y = y  
                print(f"[DEBUG] 正在进行前向传播")
            elif model_name in ["dtransformer"]:
                output, *_ = model.predict(cc.long(), cr.long(), cq.long())
                sg = nn.Sigmoid()
                y = sg(output)
                y = y[:,1:]
            elif model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"]:
                y, _ = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "gkt":
                y = model(cc.long(), cr.long())
            elif model_name == "lpkt":
                # cat = torch.cat((d["at_seqs"][:,0:1], dshft["at_seqs"]), dim=1).to(device)
                cit = torch.cat((dcur["itseqs"][:,0:1], dcur["shft_itseqs"]), dim=1)
                y = model(cq.long(), cr.long(), cit.long())
                y = y[:,1:]
                c,cshft = q,qshft#question level 
            elif model_name in ["hawkes", "hawkes_lstm", "hawkes_mamba", "mamba_hawkes_dkt"]:
                ct = torch.cat((dcur["tseqs"][:,0:1], dcur["shft_tseqs"]), dim=1)
                # csm = torch.cat((dcur["smasks"][:,0:1], dcur["smasks"]), dim=1)
                y = model(cc.long(), cq.long(), ct.long(), cr.long())#, csm.long())
                y = y[:, 1:]
            elif model_name in que_type_models and model_name not in ["lpkt", "promptkt"]:
                y = model.predict_one_step(data)
                c,cshft = q,qshft#question level 
            elif model_name in ["promptkt"]:
                y = model(dcur)
                y = y[:, 1:]
                if q.size(1) != 0:
                    c, cshft = q, qshft  # question level
            elif model_name == "dimkt":
                y = model(q.long(),c.long(),sd.long(),qd.long(),r.long(),qshft.long(),cshft.long(),sdshft.long(),qdshft.long())
            # print(f"after y: {y.shape}")
            # save predict result
            result = process_results_to_df(save_cur_predict_result(dres, c, r, cshft, rshft, m, sm, y))
            all_batches_results.append(result)
            # if save_path != "":
            #     fout.write(result+"\n")
                # print(f"wrote result!!{save_path}")
            if model_name not in ["llm", "mpllm"]:
                y = torch.masked_select(y, sm).detach().cpu()
            # print(f"pred_results:{y}")  
            t = torch.masked_select(rshft, sm).detach().cpu()
            returned_y_trues.append(t.tolist())
            returned_y_scores.append(y.tolist())
            y_trues.append(t.numpy())
            y_scores.append(y.numpy())
            test_mini_index+=1
        results_df = concat_batches(all_batches_results)
        ts = np.concatenate(y_trues, axis=0)
        ps = np.concatenate(y_scores, axis=0)
        # print(f"ts.shape: {ts.shape}, ps.shape: {ps.shape}")
        auc = safe_roc_auc(y_true=ts, y_score=ps)

        prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
        acc = metrics.accuracy_score(ts, prelabels)
        # print(f"[DEBUG] c: {c} (type: {type(c)})")
        # print(f"[DEBUG] q: {q} (type: {type(q)})")
    # if save_path != "":
    #     pd.to_pickle(dres, save_path+".pkl")
    return auc, acc ,results_df

def early_fusion(curhs, model, model_name):
    if model_name in ["dkvmn","skvmn"]:
        p = model.p_layer(model.dropout_layer(curhs[0]))
        p = torch.sigmoid(p)
        p = p.squeeze(-1)
    elif model_name in ["deep_irt"]:
        p = model.p_layer(curhs[0])
        stu_ability = model.ability_layer(curhs[0])#equ 12
        que_diff = model.diff_layer(curhs[1])#equ 13
        p = torch.sigmoid(3.0*stu_ability-que_diff)#equ 14
        p = p.squeeze(-1)
    elif model_name in ["akt","akt_moe","extrakt", "folibikt","robustkt", "dtransformer","simplekt","stablekt","cskt", "fluckt", "bakt_time", "sparsekt", "lefokt_akt", "ukt", "hcgkt", "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx",   "Transformer_template", "dbakt", "balance_akt", "llm", "qwen", "mpllm", "TransformerKT", "abqr", "multi_dataset_akt"]:
        output = model.out(curhs[0]).squeeze(-1)
        m = nn.Sigmoid()
        p = m(output)
    elif model_name == "saint":
        p = model.out(model.dropout(curhs[0]))
        p = torch.sigmoid(p).squeeze(-1)
    elif model_name == "sakt":
        p = torch.sigmoid(model.pred(model.dropout_layer(curhs[0]))).squeeze(-1)
    elif model_name == "kqn":
        logits = torch.sum(curhs[0] * curhs[1], dim=1) # (batch_size, max_seq_len)
        p = model.sigmoid(logits)
    elif model_name == "hawkes":
        p = curhs[0].sigmoid()
    elif model_name == "lpkt":
        p = model.sig(model.linear_5(torch.cat((curhs[1], curhs[0]), 1))).sum(1) / model.d_k
    return p

def late_fusion(dcur, curdf, fusion_type=["mean", "vote", "all"]):
    high, low = [], []
    for pred in curdf["preds"]:
        if pred >= 0.5:
            high.append(pred)
        else:
            low.append(pred)

    if "mean" in fusion_type:
        dcur.setdefault("late_mean", [])
        dcur["late_mean"].append(round(float(curdf["preds"].mean()), 4))
    if "vote" in fusion_type:
        dcur.setdefault("late_vote", [])
        correctnum = list(curdf["preds"]>=0.5).count(True)
        late_vote = np.mean(high) if correctnum / len(curdf["preds"]) >= 0.5 else np.mean(low)
        dcur["late_vote"].append(late_vote)
    if "all" in fusion_type:
        dcur.setdefault("late_all", [])
        late_all = np.mean(high) if correctnum == len(curdf["preds"]) else np.mean(low)
        dcur["late_all"].append(late_all)
    return 

def effective_fusion(df, model, model_name, fusion_type):
    dres = dict()
    df = df.groupby("qidx", as_index=True, sort=True)#.mean()

    curhs, curr = [[], []], []
    dcur = {"late_trues": [], "qidxs": [], "questions": [], "concepts": [], "row": [], "concept_preds": []}
    
    for ui in df:
        # 一题一题处理
        curdf = ui[1]
        if model_name in hasearly and model_name not in ["kqn","lpkt","deep_irt"]:
            curhs[0].append(curdf["hidden"].mean().astype(float))
        elif model_name == "kqn":
            curhs[0].append(curdf["ek"].mean().astype(float))
            curhs[1].append(curdf["es"].mean().astype(float))
        elif model_name == "lpkt":
            curhs[0].append(curdf["h"].mean().astype(float))
            curhs[1].append(curdf["e_data"].mean().astype(float))
        elif model_name == "deep_irt":
            curhs[0].append(curdf["h"].mean().astype(float))
            curhs[1].append(curdf["k"].mean().astype(float))
        else:
            # print(f"model: {model_name} has no early fusion res!")
            pass

        curr.append(int(curdf["response"].mean()))
        dcur["late_trues"].append(int(curdf["response"].mean()))
        dcur["qidxs"].append(ui[0])
        dcur["row"].append(int(curdf["row"].mean()))
        dcur["questions"].append(",".join([str(int(s)) for s in curdf["questions"].tolist()]))
        dcur["concepts"].append(",".join([str(int(s)) for s in curdf["concepts"].tolist()]))
        late_fusion(dcur, curdf)
        # save original predres in concepts
        dcur["concept_preds"].append(",".join([str(round(s, 4)) for s in (curdf["preds"].tolist())]))

    for key in dcur:
        dres.setdefault(key, [])
        dres[key].append(np.array(dcur[key]))
    # early fusion
    if "early_fusion" in fusion_type and model_name in hasearly:
        curhs = [torch.from_numpy(np.asarray(curh, dtype=np.float32)).to(device) for curh in curhs]
        curr = torch.from_numpy(np.asarray(curr, dtype=np.int64)).to(device)
        p = early_fusion(curhs, model, model_name)
        dres.setdefault("early_trues", [])
        dres["early_trues"].append(curr.cpu().numpy())
        dres.setdefault("early_preds", [])
        dres["early_preds"].append(p.cpu().numpy())
    return dres

def group_fusion(dmerge, model, model_name, fusion_type, fout):
    hs, sms, cq, cc, rs, ps, qidxs, rests, orirows = dmerge["hs"], dmerge["sm"], dmerge["cq"], dmerge["cc"], dmerge["cr"], dmerge["y"], dmerge["qidxs"], dmerge["rests"], dmerge["orirow"]
    if cq.shape[1] == 0:
        cq = cc


    
    alldfs, drest = [], dict() # not predict infos!
    # print(f"real bz in group fusion: {rs.shape[0]}")
    realbz = rs.shape[0]
    sms_cpu = sms.cpu().numpy()
    qidxs_cpu = qidxs.cpu().numpy()
    rests_cpu = rests.cpu().numpy()
    orirows_cpu = [orirows[bz].cpu().numpy() for bz in range(realbz)]
    ps_cpu = ps.cpu().numpy()
    cq_cpu = cq.cpu().numpy()
    cc_cpu = cc.cpu().numpy()
    rs_cpu = rs.cpu().numpy()
    if model_name in hasearly and model_name not in ["kqn","lpkt","deep_irt"]:
        hs0_cpu = hs[0].cpu().numpy()
    elif model_name == "kqn":
        hs0_cpu = hs[0].cpu().numpy()
        hs1_cpu = hs[1].cpu().numpy()
    elif model_name == "lpkt":
        hs0_cpu = hs[0].cpu().numpy()
        hs1_cpu = hs[1].cpu().numpy()
    elif model_name == "deep_irt":
        hs0_cpu = hs[0].cpu().numpy()
        hs1_cpu = hs[1].cpu().numpy()
    for bz in range(rs.shape[0]):

        cursm = np.concatenate(([0], sms_cpu[bz]))
        curqidxs = np.concatenate(([-1], qidxs_cpu[bz]))
        currests = np.concatenate(([-1], rests_cpu[bz]))
        # print(f"[DEBUG] orirows[bz].shape: {orirows[bz].shape} (type: {type(orirows[bz].shape)})")
        currows = np.concatenate(([-1], orirows_cpu[bz]))


        curps = np.concatenate(([-1], ps_cpu[bz]))
        # print(f"qid: {len(curqidxs)}, select: {len(cursm)}, response: {len(rs[bz].cpu().tolist())}, preds: {len(curps)}")
        df = pd.DataFrame({"qidx": curqidxs, "rest": currests, "row": currows, "select": cursm,
                "questions": cq_cpu[bz], "concepts": cc_cpu[bz], "response": rs_cpu[bz], "preds": curps})

        if model_name in hasearly and model_name not in ["kqn","lpkt","deep_irt"]:
            df["hidden"] = [np.array(a) for a in hs0_cpu[bz]]
        elif model_name == "kqn":
            df["ek"] = [np.array(a) for a in hs0_cpu[bz]]
            df["es"] = [np.array(a) for a in hs1_cpu[bz]]
        elif model_name == "lpkt":
            # print(f"hidden:{hs[0].shape}")
            df["h"] = [np.array(a) for a in hs0_cpu[bz]]
            # print(f"e_data:{hs[1].shape}")
            df["e_data"] = [np.array(a) for a in hs1_cpu[bz]]
        elif model_name == "deep_irt":
            df["h"] = [np.array(a) for a in hs0_cpu[bz]]
            df["k"] = [np.array(a) for a in hs1_cpu[bz]]

        df = df[df["select"] != 0]

        alldfs.append(df)
    
    effective_dfs, rest_start = [], -1
    flag = False
    for i in range(len(alldfs) - 1, -1, -1):
        df = alldfs[i]
        counts = (df["rest"] == 0).value_counts()
        if not flag and False not in counts: # has no question rest > 0
            flag =True
            effective_dfs.append(df)
            rest_start = i + 1
        elif flag:
            effective_dfs.append(df)
    if rest_start == -1:
        rest_start = 0
    # merge rest
    for key in dmerge.keys():
        if key == "hs":
            drest[key] = []
            if model_name in hasearly and model_name not in ["kqn","lpkt","deep_irt"]:
                drest[key] = [dmerge[key][0][rest_start:]]
            elif model_name in ["kqn","lpkt","deep_irt"]:
                drest[key] = [dmerge[key][0][rest_start:], dmerge[key][1][rest_start:]]             
        else:
            drest[key] = dmerge[key][rest_start:] 
    restlen = drest["cr"].shape[0]

    if effective_dfs:
        df = pd.concat(effective_dfs, ignore_index=True)
    else:
        df = pd.DataFrame()
    # print(f"real bz: {realbz}, effective_dfs: {len(effective_dfs)}, rest_start: {rest_start}, drestlen: {restlen}, predict infos: {df.shape}")

    if df.shape[0] == 0:
        return {}, drest

    dres = effective_fusion(df, model, model_name, fusion_type)
            
    dfinal = dict()
    for key in dres:
        dfinal[key] = np.concatenate(dres[key], axis=0)
    early = False
    if model_name in hasearly and "early_fusion" in fusion_type:
        early = True
    save_question_res(dfinal, fout, early)
    return dfinal , drest


from concurrent.futures import ThreadPoolExecutor
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
from tqdm import tqdm  # 用于进度条显示

async def evaluate_llm_question_async(
    model, 
    test_loader, 
    model_name, 
    fusion_type=["early_fusion", "late_fusion"], 
    save_path="",
    max_concurrent_batches=10
):
    """高度并发的LLM模型评估函数"""
    if save_path != "":
        fout = open(save_path, "w", encoding="utf8")
        fout.write("\t".join(["orirow", "qidx", "questions", "concepts", "concept_preds", "late_trues", "late_mean", "late_vote", "late_all", "early_trues", "early_preds"]) + "\n")
    
    with torch.no_grad():
        dinfos = dict()
        dhistory = dict()
        history_keys = ["hs", "sm", "cq", "cc", "cr", "y", "qidxs", "rests", "orirow"]
        y_trues, y_scores = [], []
        lenc = 0
        
        # 创建批次处理队列
        batch_queue = asyncio.Queue()
        results_queue = asyncio.Queue()
        
        # 生产者协程：将批次数据放入队列
        async def producer():
            for batch_idx, data in enumerate(test_loader):
                await batch_queue.put((batch_idx, data))
            await batch_queue.put(None)  # 结束信号
        
        # 消费者协程：处理批次数据
        async def consumer():
            while True:
                item = await batch_queue.get()
                if item is None:
                    break
                
                batch_idx, data = item
                dcurori, dqtest = data
                q, c, r = dcurori["qseqs"], dcurori["cseqs"], dcurori["rseqs"]
                qshft, cshft, rshft = dcurori["shft_qseqs"], dcurori["shft_cseqs"], dcurori["shft_rseqs"]
                m, sm = dcurori["masks"], dcurori["smasks"]
                
                q, c, r, qshft, cshft, rshft, m, sm = q.to(device), c.to(device), r.to(device), qshft.to(device), cshft.to(device), rshft.to(device), m.to(device), sm.to(device)
                qidxs, rests, orirow = dqtest["qidxs"], dqtest["rests"], dqtest["orirow"]
                
                # LLM特有的处理逻辑
                batch_q_data = torch.cat((q[:,0:1], qshft), dim=1).long()
                batch_pid_data = torch.cat((c[:,0:1], cshft), dim=1).long()
                batch_target_data = torch.cat((r[:,0:1], rshft), dim=1).long()
                
                # 异步获取预测结果
                predictions = await model._process_batch(
                    batch_q_data.cpu().numpy().tolist(),
                    batch_pid_data.cpu().numpy().tolist(),
                    batch_target_data.cpu().numpy().tolist()
                )
                predictions = np.array(predictions)
                
                y = torch.from_numpy(predictions).float().to(device)
                y = y[:, 1:]
                
                concepty = torch.masked_select(y, sm).detach().cpu()
                conceptt = torch.masked_select(rshft, sm).detach().cpu()

                # 准备数据用于融合
                dcur = {
                    "hs": [torch.zeros_like(y).unsqueeze(0)],
                    "sm": sm,
                    "cq": torch.cat((q[:,0:1], qshft), dim=1),
                    "cc": torch.cat((c[:,0:1], cshft), dim=1),
                    "cr": torch.cat((r[:,0:1], rshft), dim=1),
                    "y": y,
                    "qidxs": qidxs,
                    "rests": rests,
                    "orirow": orirow
                }
                
                await results_queue.put((batch_idx, concepty, conceptt, dcur))
        
        # 启动多个消费者
        consumers = [asyncio.create_task(consumer()) for _ in range(max_concurrent_batches)]
        
        # 运行生产者和消费者
        await asyncio.gather(producer(), *consumers)
        
        # 处理结果（按批次顺序）
        results = []
        while not results_queue.empty():
            results.append(await results_queue.get())
        
        # 按批次顺序排序
        results.sort(key=lambda x: x[0])
        
        # 合并结果
        for _, concepty, conceptt, dcur in results:
            y_trues.append(conceptt.numpy())
            y_scores.append(concepty.numpy())
            
            # 合并历史数据
            dmerge = dict()
            for key in history_keys:
                if len(dhistory) == 0:
                    dmerge[key] = dcur[key]
                else:
                    if key == "hs":
                        dmerge[key] = [torch.cat((dhistory[key][0], dcur[key][0]), dim=0)]
                    else:
                        dmerge[key] = torch.cat((dhistory[key], dcur[key]), dim=0)
            
            dcur, dhistory = group_fusion(dmerge, model, model_name, fusion_type, fout)
            for key in dcur:
                dinfos.setdefault(key, [])
                dinfos[key].append(dcur[key])

        # 计算评估指标
        aucs, accs = dict(), dict()
        ts = np.concatenate(y_trues, axis=0)
        ps = np.concatenate(y_scores, axis=0)
        
        auc = metrics.roc_auc_score(y_true=ts, y_score=ps)
        prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
        acc = metrics.accuracy_score(ts, prelabels)
        aucs["concepts"] = auc
        accs["concepts"] = acc

        for key in dinfos:
            if key not in ["late_mean", "late_vote", "late_all", "early_preds"]:
                continue
            ts = np.concatenate(dinfos['late_trues'], axis=0)
            ps = np.concatenate(dinfos[key], axis=0)
            auc = metrics.roc_auc_score(y_true=ts, y_score=ps)
            prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
            acc = metrics.accuracy_score(ts, prelabels)
            aucs[key] = auc
            accs[key] = acc
    
    if save_path != "":
        fout.close()
        
    return aucs, accs
def evaluate_question(model, test_loader, model_name, fusion_type=["early_fusion", "late_fusion"], save_path=""):
    if model_name == 'qikt_mamba':
        from .qikt_question_evaluation import evaluate_joint_questions
        return evaluate_joint_questions(model, test_loader, save_path)
    # dkt / dkt+ / dkt_forget / atkt: give past -> predict all. has no early fusion!!!
    # dkvmn / akt / saint: give cur -> predict cur
    # sakt: give past+cur -> predict cur
    # kqn: give past+cur -> predict cur
    eval_student_state_manager = None
    if model_name == "long_dkt":
        from pykt.models.long_dkt import StudentHiddenStateManager
        hidden_size = getattr(model, 'emb_size', 256)
        num_layers = getattr(model, 'num_layers', 1)
        
        eval_student_state_manager = StudentHiddenStateManager(
            data_config_path="../configs/data_config.json",
            hidden_size=hidden_size,
            num_layers=num_layers,
            mode="eval"  # 标记为评估模式，确保与训练模式分离
        )

    if save_path != "":
    # 检查文件是否存在且不为空
        file_exists = os.path.exists(save_path) and os.path.getsize(save_path) > 0
        fout = open(save_path, "a", encoding="utf8")
        # 仅在文件不存在或为空时写入表头
        if not file_exists:
            if model_name in hasearly:
                fout.write("\t".join(["orirow", "qidx", "questions", "concepts", "concept_preds", "late_trues", "late_mean", "late_vote", "late_all", "early_trues", "early_preds"]) + "\n")
            else:
                fout.write("\t".join(["orirow", "qidx", "questions", "concepts", "concept_preds", "late_trues", "late_mean", "late_vote", "late_all"]) + "\n")
    with torch.no_grad():
        dinfos = dict()
        dhistory = dict()
        history_keys = ["hs", "sm", "cq", "cc", "cr", "y", "qidxs", "rests", "orirow"]
        # for key in history_keys:
        #     dhistory[key] = []
        y_trues, y_scores = [], []
        lenc = 0
        for batch_idx, data in enumerate(test_loader):
            total_batches = len(test_loader)
            current_batch = batch_idx + 1  # 从1开始计数
            # if current_batch > 14:  # 限制只处理前15个batch
            #     break
            # print(f"正在处理第 {current_batch}/{total_batches} 个batch")
            if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
                dcurori, dgaps, dqtest = data
            else:
                dcurori, dqtest = data

            if model_name in ["dimkt"]:
                q, c, r ,sd, qd= dcurori["qseqs"], dcurori["cseqs"], dcurori["rseqs"],dcurori["sdseqs"],dcurori["qdseqs"]
                qshft, cshft, rshft, sdshft, qdshft = dcurori["shft_qseqs"], dcurori["shft_cseqs"], dcurori["shft_rseqs"], dcurori["shft_sdseqs"],dcurori["shft_qdseqs"]
                # sd, qd, sdshft, qdshft = sd.to(device), qd.to(device), sdshft.to(device), qdshft.to(device)
                sd = sd.to(device)
                qd = qd.to(device)
                sdshft = sdshft.to(device)
                qdshft = qdshft.to(device)
            else:    
                q, c, r = dcurori["qseqs"], dcurori["cseqs"], dcurori["rseqs"]
                qshft, cshft, rshft = dcurori["shft_qseqs"], dcurori["shft_cseqs"], dcurori["shft_rseqs"]
            m, sm = dcurori["masks"], dcurori["smasks"]
            q, c, r, qshft, cshft, rshft, m, sm = q.to(device), c.to(device), r.to(device), qshft.to(device), cshft.to(device), rshft.to(device), m.to(device), sm.to(device)
            qidxs, rests, orirow = dqtest["qidxs"], dqtest["rests"], dqtest["orirow"]
            lenc += q.shape[0]
            # print("="*20)
            # print(f"start predict seqlen: {lenc}")
            if model_name not in ["llm", "mpllm"]:
                model.eval()
            
            # print(f"before y: {y.shape}")
            cq = torch.cat((q[:,0:1], qshft), dim=1)
            cc = torch.cat((c[:,0:1], cshft), dim=1)
            cr = torch.cat((r[:,0:1], rshft), dim=1)
            dcur = dict()
            if model_name in ["dkvmn","skvmn"]:
                y, h = model(cc.long(), cr.long(), True)
                y = y[:,1:]
            elif model_name in ["deep_irt"]:
                y, h, k = model(cc.long(), cr.long(), True)
                y = y[:,1:]
                
            elif model_name in ["bakt_time", "dbakt"]:
                y, h = model(dcurori, dgaps, qtest=True, train=False)
                y = y[:,1:]
                # start_hemb = torch.tensor([-1] * (h.shape[0] * h.shape[2])).reshape(h.shape[0], 1, h.shape[2]).to(device)
                # print(start_hemb.shape, h.shape)
                # h = torch.cat((start_hemb, h), dim=1) # add the first hidden emb
            elif model_name in ["simplekt","stablekt", "sparsekt", "cskt", "ukt", "hcgkt"]:
                y, h = model(dcurori, qtest=True, train=False)
                y = y[:,1:]
            elif model_name in ["abqr"]:
                y = model(dcurori, qtest=True, train=False)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["rekt"]:
                y, h = model(dcurori, qtest=True, train=False)
            elif model_name in ["TransformerKT"]:
                y = model(cc.long(), cr.long(), cq.long(), True)
                y = y[:,1:]
            elif model_name in ["akt","akt_moe","extrakt", "folibikt","fluckt","robustkt", "lefokt_akt", "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx",   "Transformer_template", "balance_akt", "qwen", "multi_dataset_akt"]:
                y, reg_loss, h = model(cc.long(), cr.long(), cq.long(), True)
                y = y[:,1:]
            elif model_name in ["llm", "mpllm"]:
                batch_q_data = cc.long()
                batch_pid_data = cq.long()
                batch_target_data = cr.long()
                
                # 直接进行前向传播，不检查缓存
                print(f"[DEBUG] 正在进行前向传播")
                predictions = model.forward(
                    batch_q_data.cpu().numpy().tolist(),  # 转换为Python列表
                    batch_pid_data.cpu().numpy().tolist(),
                    batch_target_data.cpu().numpy().tolist()
                )
                
                # 检查预测结果是否有NaN
                if np.isnan(predictions).any():
                    raise ValueError("前向传播结果包含NaN值，请检查模型或输入数据")
                
                y = torch.from_numpy(predictions).float().to(device)
                # print(f"[DEBUG] y.shape: {y.shape} (type: {type(y.shape)})")
                y = y[:, 1:]  # 不需要[:,1:]，因为已经是最终预测
                # print(f"[DEBUG] y2.shape: {y.shape} (type: {type(y.shape)})")

            elif model_name in ["dtransformer"]:
                output, h, *_ = model.predict(cc.long(), cr.long(), cq.long())
                sg = nn.Sigmoid()
                y = sg(output)
                y = y[:,1:]
            elif model_name == "saint":
                y, h = model(cq.long(), cc.long(), r.long(), True)
                y = y[:,1:]
            elif model_name == "sakt":
                y, h = model(c.long(), r.long(), cshft.long(), True)
                start_hemb = torch.tensor([-1] * (h.shape[0] * h.shape[2])).reshape(h.shape[0], 1, h.shape[2]).to(device)
                # print(start_hemb.shape, h.shape)
                h = torch.cat((start_hemb, h), dim=1) # add the first hidden emb
            elif model_name == "kqn":
                y, ek, es = model(c.long(), r.long(), cshft.long(), True)
                # print(f"ek: {ek.shape},  es: {es.shape}")
                start_hemb = torch.tensor([-1] * (ek.shape[0] * ek.shape[2])).reshape(ek.shape[0], 1, ek.shape[2]).to(device)
                ek = torch.cat((start_hemb, ek), dim=1) # add the first hidden emb
                es = torch.cat((start_hemb, es), dim=1) # add the first hidden emb  
            elif model_name in ["atdkt"]:
                y = model(dcurori)#c.long(), r.long(), q.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "mult_dataset_dkt", "mamba_dkt"]:
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "long_dkt":
                uids = dcurori["uid"].to(device)
                if eval_student_state_manager is not None:
                    # 获取当前批次学生的隐藏状态
                    initial_states = eval_student_state_manager.get_student_states(uids)
                    
                    # 调用模型时传入初始隐藏状态
                    y, final_states = model(c.long(), r.long(), initial_states)
                    
                    # 更新学生的隐藏状态
                    eval_student_state_manager.update_student_states(uids, final_states[0], final_states[1])
                else:
                    # 如果没有状态管理器，使用原来的方式
                    y = model(c.long(), r.long())
                
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["balance_dkt"]:
                y = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["dkt_forget"]:
                y = model(c.long(), r.long(), dgaps)
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"]:
                y, _ = model(c.long(), r.long())
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif model_name == "gkt":
                y = model(cc.long(), cr.long())
            elif model_name in ["hawkes", "hawkes_lstm", "hawkes_mamba", "mamba_hawkes_dkt"]:
                ct = torch.cat((dcurori["tseqs"][:,0:1], dcurori["shft_tseqs"]), dim=1)
                y, h = model(cc.long(), cq.long(), ct.long(), cr.long(), True)
                y = y[:, 1:]
            elif model_name == "lpkt":
                cit = torch.cat((dcurori["itseqs"][:,0:1], dcurori["shft_itseqs"]), dim=1)
                y, h, e_data = model(cq.long(), cr.long(), cit.long(), at_data=None, qtest=True)
                start_hemb = torch.tensor([-1] * (h.shape[0] * h.shape[2])).reshape(h.shape[0], 1, h.shape[2]).to(device) # add the first hidden emb
                h = torch.cat((start_hemb, h), dim=1)
                # e_data = torch.cat((start_hemb, e_data), dim=1)
                y = y[:, 1:]
            elif model_name == "dimkt":
                y = model(q.long(),c.long(),sd.long(),qd.long(),r.long(),qshft.long(),cshft.long(),sdshft.long(),qdshft.long())

            # print(f"[DEBUG] concepty: {y.shape} (type: {type(y)})")
            concepty = torch.masked_select(y, sm).detach().cpu()
            conceptt = torch.masked_select(rshft, sm).detach().cpu()

            y_trues.append(conceptt.numpy())
            y_scores.append(concepty.numpy())

            # hs, sms, rs, ps, qidxs, model, model_name, fusion_type
            hs = []
            if model_name == "kqn":
                hs = [ek, es]
            elif model_name == "lpkt":
                hs = [h, e_data]
            elif model_name == "deep_irt":
                hs = [h,k]
            elif model_name in hasearly:
                hs = [h]
            dcur["hs"], dcur["sm"], dcur["cq"], dcur["cc"], dcur["cr"], dcur["y"], dcur["qidxs"], dcur["rests"], dcur["orirow"] = hs, sm, cq, cc, cr, y, qidxs, rests, orirow
            # merge history
            dmerge = dict()
            for key in history_keys:
                if len(dhistory) == 0:
                    dmerge[key] = dcur[key]
                else:
                    if key == "hs":
                        dmerge[key] = []
                        if model_name == "kqn":
                            dmerge[key] = [[], []]
                            dmerge[key][0] = torch.cat((dhistory[key][0], dcur[key][0]), dim=0)
                            dmerge[key][1] = torch.cat((dhistory[key][1], dcur[key][1]), dim=0)
                        elif model_name == "lpkt":
                            dmerge[key] = [[], []]
                            dmerge[key][0] = torch.cat((dhistory[key][0], dcur[key][0]), dim=0)
                            dmerge[key][1] = torch.cat((dhistory[key][1], dcur[key][1]), dim=0)
                        elif model_name == "deep_irt":
                            dmerge[key] = [[], []]
                            dmerge[key][0] = torch.cat((dhistory[key][0], dcur[key][0]), dim=0)
                            dmerge[key][1] = torch.cat((dhistory[key][1], dcur[key][1]), dim=0)
                        elif model_name in hasearly:
                            dmerge[key] = [torch.cat((dhistory[key][0], dcur[key][0]), dim=0)]                            
                    else:
                        dmerge[key] = torch.cat((dhistory[key], dcur[key]), dim=0)
                
            dcur, dhistory = group_fusion(dmerge, model, model_name, fusion_type, fout)
            for key in dcur:
                dinfos.setdefault(key, [])
                dinfos[key].append(dcur[key])

            if "early_fusion" in dinfos and "late_fusion" in dinfos:
                assert dinfos["early_trues"][-1].all() == dinfos["late_trues"][-1].all()
            # import sys
            # sys.exit()
        # ori concept eval
        aucs, accs = dict(), dict()
        # print(f"Length of ts: {(y_trues)}, Length of ps: {(y_scores)}")  # 调试输出
        assert len(y_trues) == len(y_scores), "Mismatch in label and prediction lengths"
        # for i in range(len(y_trues)):
        #     print(f"Batch {i}: y_trues shape {y_trues[i].shape}, y_scores shape {y_scores[i].shape}")
        ts = np.concatenate(y_trues, axis=0)
        ps = np.concatenate(y_scores, axis=0)
        # print(f"ts.shape: {ts.shape}, ps.shape: {ps.shape}")
        auc = safe_roc_auc(y_true=ts, y_score=ps)

        
        prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
        acc = metrics.accuracy_score(ts, prelabels)
        aucs["concepts"] = auc
        accs["concepts"] = acc
        print(f"[DEBUG] auc: {auc} (type: {type(auc)})")

        # print(f"dinfos: {dinfos.keys()}")
        late_trues_concat = np.concatenate(dinfos['late_trues'], axis=0) if 'late_trues' in dinfos else None
        for key in dinfos:
            if key not in ["late_mean", "late_vote", "late_all", "early_preds"]:
                continue
            ts = late_trues_concat # early_trues == late_trues
            ps = np.concatenate(dinfos[key], axis=0)
            # print(f"key: {key}, ts.shape: {ts.shape}, ps.shape: {ps.shape}")
            auc = safe_roc_auc(y_true=ts, y_score=ps)
            prelabels = (np.asarray(ps) >= 0.5).astype(np.int64)
            acc = metrics.accuracy_score(ts, prelabels)
            aucs[key] = auc
            accs[key] = acc
    return aucs, accs


def log2(t):
    import math
    return round(math.log(t+1, 2))

def calC(row, data_config):
    repeated_gap, sequence_gap, past_counts = [], [], []
    uid = row["uid"]
    # default: concepts
    skills = row["concepts"].split(",")
    timestamps = row["timestamps"].split(",")
    dlastskill, dcount = dict(), dict()
    pret = None
    idx = -1
    for s, t in zip(skills, timestamps):
        idx += 1
        s, t = int(s), int(t)
        if s not in dlastskill or s == -1:
            curRepeatedGap = 0
        else:
            curRepeatedGap = log2((t - dlastskill[s]) / 1000 / 60) + 1 # minutes
        dlastskill[s] = t

        repeated_gap.append(curRepeatedGap)
        if pret == None or t == -1:
            curLastGap = 0
        else:
            curLastGap = log2((t - pret) / 1000 / 60) + 1
        pret = t
        sequence_gap.append(curLastGap)

        dcount.setdefault(s, 0)
        ccount = log2(dcount[s])
        ccount = data_config["num_pcount"] - 1 if ccount >= data_config["num_pcount"] else ccount
        past_counts.append(ccount)
        
        dcount[s] += 1
    return repeated_gap, sequence_gap, past_counts           

def get_info_dkt_forget(row, data_config):
    dforget = dict()
    rgap, sgap, pcount = calC(row, data_config)

    ## TODO
    dforget["rgaps"], dforget["sgaps"], dforget["pcounts"] = rgap, sgap, pcount
    return dforget

def evaluate_splitpred_question(model, data_config, testf, model_name, save_path="", use_pred=False, train_ratio=0.2, atkt_pad=False):
    if save_path != "":
        fout = open(save_path, "w", encoding="utf8")
    if model_name == "lpkt":
        at2idx, it2idx = generate_time2idx(data_config)
    with torch.no_grad():
        y_trues = []
        y_scores = []
        dres = dict()
        idx = 0
        df = pd.read_csv(testf)
        dcres, dqres = {"trues": [], "preds": []}, {"trues": [], "late_mean": [], "late_vote": [], "late_all": []}
        for i, row in df.iterrows():
            # print(f"idx: {idx}")
            # if idx == 2:
            #     import sys
            #     sys.exit()
            model.eval()

            dforget = dict() if model_name not in ["dkt_forget", "bakt_time"] else get_info_dkt_forget(row, data_config)

            concepts, responses = row["concepts"].split(","), row["responses"].split(",")
            ###
            # for AAAI competation
            rs = []
            for item in responses:
                newr = item if item != "-1" else "0" # default -1 to 0
                rs.append(newr)
            responses = rs
            ###
            curl = len(responses)

            # print("="*20)
            is_repeat = ["0"] * curl if "is_repeat" not in row else row["is_repeat"].split(",")
            is_repeat = [int(s) for s in is_repeat]
            questions = [] if "questions" not in row else row["questions"].split(",")
            times = [] if "timestamps" not in row else row["timestamps"].split(",")
            if model_name == "lpkt":
                if times != []:
                    times = [int(x) for x in times]
                    shft_times = [0] + times[:-1]
                    it_times = np.maximum(np.minimum((np.array(times) - np.array(shft_times)) // 60, 43200),-1)
                else:
                    it_times = np.ones(len(concepts)).astype(int)
                it_times = [it2idx.get(str(t)) for t in it_times]
            elif model_name == "dimkt":
                sds = {}
                qds = {}
                dataset_name = data_config["dpath"].split("/")[-1]
                with open(f'/root/autodl-nas/project/pykt_nips2022/data/{dataset_name}/skills_difficult_{model.difficult_levels}.csv','r',encoding="UTF8") as f:
                    reader = csv.reader(f)
                    sds_keys = next(reader)
                    sds_vals = next(reader)
                    for i in range(len(sds_keys)):
                        sds[int(sds_keys[i])] = int(sds_vals[i])
                with open(f'/root/autodl-nas/project/pykt_nips2022/data/{dataset_name}/questions_difficult_{model.difficult_levels}.csv','r',encoding="UTF8") as f:
                    reader = csv.reader(f)
                    qds_keys = next(reader)
                    qds_vals = next(reader)
                    for i in range(len(qds_keys)):
                        qds[int(qds_keys[i])] = int(qds_vals[i])
                interaction_num = 0
                dqtest = {"qidxs":[],"rests":[], "orirow":[]}
                sds_keys = [int(_) for _ in sds_keys]
                qds_keys = [int(_) for _ in qds_keys]

                seq_sds, seq_qds = [], []
                temp = [int(_) for _ in row["concepts"].split(",")]
                for j in temp:
                    if j == -1:
                        seq_sds.append(-1)
                    elif j not in sds_keys:
                        seq_sds.append(1)
                    else:
                        seq_sds.append(int(sds[j]))

                temp = [int(_) for _ in row["questions"].split(",")]
                for j in temp:
                    if j == -1:
                        seq_qds.append(-1)
                    elif j not in qds_keys:
                        seq_qds.append(1)
                    else:
                        seq_qds.append(int(qds[j]))

            qlen, qtrainlen, ctrainlen = get_cur_teststart(is_repeat, train_ratio)
            # print(f"idx: {idx}, qlen: {qlen}, qtrainlen: {qtrainlen}, ctrainlen: {ctrainlen}")
            # print(concepts)
            # print(responses)
            cq = torch.tensor([int(s) for s in questions]).to(device)
            cc = torch.tensor([int(s) for s in concepts]).to(device)
            cr = torch.tensor([int(s) for s in responses]).to(device)
            ct = torch.tensor([int(s) for s in times]).to(device)
            dtotal = {"cq": cq, "cc": cc, "cr": cr, "ct": ct}
            if model_name == "lpkt":
                cit = torch.tensor([int(s) for s in it_times]).to(device)
                dtotal["cit"] = cit
            elif model_name == "dimkt":
                # print(f"cq:{cq}")
                # print(f"seq_sds:{seq_sds}")
                csd = torch.tensor(seq_sds).to(device)
                cqd = torch.tensor(seq_qds).to(device)
                dtotal["csd"] = csd
                dtotal["cqd"] = cqd
            # print(f"cc: {cc[0:ctrainlen]}")
            curcin, currin = cc[0:ctrainlen].unsqueeze(0), cr[0:ctrainlen].unsqueeze(0)
            # print(f"cin6: {curcin}")
            # print(f"rin6: {currin}")
            curqin = cq[0:ctrainlen].unsqueeze(0) if cq.shape[0] > 0 else cq
            curtin = ct[0:ctrainlen].unsqueeze(0) if ct.shape[0] > 0 else ct
            if model_name == "lpkt":
                curitin = cit[0:ctrainlen].unsqueeze(0) if cit.shape[0] > 0 else cit
            elif model_name == "dimkt":
                cursdin= csd[0:ctrainlen].unsqueeze(0) if csd.shape[0] > 0 else csd
                curqdin = cqd[0:ctrainlen].unsqueeze(0) if cqd.shape[0] > 0 else cqd
            dcur = {"curqin": curqin, "curcin": curcin, "currin": currin, "curtin": curtin}
            if model_name == "lpkt":
                dcur["curitin"] = curitin
            elif model_name == "dimkt":
                dcur["cursdin"] = cursdin
                dcur["curqdin"] = curqdin
            curdforget = dict()
            for key in dforget:
                dforget[key] = torch.tensor(dforget[key]).to(device)
                curdforget[key] = dforget[key][0:ctrainlen].unsqueeze(0)
            # print(f"curcin: {curcin}")
            t = ctrainlen

            ### 如果不用预测结果，可以从这里并行了
            
            if not use_pred:
                uid, end = row["uid"], curl
                qidx = qtrainlen
                # qidxs, ctrues, cpreds = predict_each_group2(curdforget, dforget, is_repeat, qidx, uid, idx, curqin, curcin, currin, model_name, model, t, cq, cc, cr, end, fout, atkt_pad)
                # qidxs, ctrues, cpreds = predict_each_group2(curdforget, dforget, is_repeat, qidx, uid, idx, dcur, model_name, model, t, dtotal, end, fout, atkt_pad)
                qidxs, ctrues, cpreds = predict_each_group2(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad)
                # 计算
                save_currow_question_res(idx, dcres, dqres, qidxs, ctrues, cpreds, uid, fout)
            else:
                qidx = qtrainlen
                while t < curl:
                    rtmp = [t]
                    for k in range(t+1, curl):
                        if is_repeat[k] != 0:
                            rtmp.append(k)
                        else:
                            break

                    end = rtmp[-1]+1
                    uid = row["uid"]
                    if model_name == "lpkt":
                        curqin, curcin, currin, curtin, curitin, curdforget, ctrues, cpreds = predict_each_group(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad)
                        dcur = {"curqin": curqin, "curcin": curcin, "currin": currin, "curtin": curtin, "curitin": curitin}
                    elif model_name == "dimkt":
                        curqin, curcin, currin, curtin, cursdin, curqdin, ctrues, cpreds = predict_each_group(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad)
                        dcur = {"curqin": curqin, "curcin": curcin, "currin": currin, "curtin": curtin, "cursdin": cursdin, "curqdin":curqdin}
                    else:
                        curqin, curcin, currin, curtin, curdforget, ctrues, cpreds = predict_each_group(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad)
                        dcur = {"curqin": curqin, "curcin": curcin, "currin": currin, "curtin": curtin}
                    late_mean, late_vote, late_all = save_each_question_res(dcres, dqres, ctrues, cpreds)    
   
                    fout.write("\t".join([str(idx), str(uid), str(qidx), str(late_mean), str(late_vote), str(late_all)]) + "\n")      
                    t = end
                    qidx += 1
            idx += 1

        try: 
            dfinal = cal_predres(dcres, dqres)
            for key in dfinal:
                fout.write(key + "\t" + str(dfinal[key]) + "\n")
        except:
            print(f"can't output auc and accuracy!")
            dfinal = dict()
    return dfinal

def get_cur_teststart(is_repeat, train_ratio):
    curl = len(is_repeat)
    # print(is_repeat)
    qlen = is_repeat.count(0)
    qtrainlen = int(qlen * train_ratio)
    qtrainlen = 1 if qtrainlen == 0 else qtrainlen
    qtrainlen = qtrainlen - 1 if qtrainlen == qlen else qtrainlen
    # get real concept len
    ctrainlen, qidx = 0, 0
    i = 0
    while i < curl:
        if is_repeat[i] == 0:
            qidx += 1
        # print(f"i: {i}, curl: {curl}, qidx: {qidx}, qtrainlen: {qtrainlen}")
        # qtrainlen = 7 if qlen>7 else qtrainlen
        if qidx == qtrainlen:
            break
        i += 1
    for j in range(i+1, curl):
        if is_repeat[j] == 0:
            ctrainlen = j
            break
    return qlen, qtrainlen, ctrainlen

# def predict_each_group(curdforget, dforget, is_repeat, qidx, uid, idx, curqin, curcin, currin, model_name, model, t, cq, cc, cr, end, fout, atkt_pad=False, maxlen=200):
def predict_each_group(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad=False, maxlen=200):
    """use the predict result as next question input
    """
    curqin, curcin, currin, curtin = dcur["curqin"], dcur["curcin"], dcur["currin"], dcur["curtin"]
    # print(f"cin8:{curcin}")
    # print(f"rin8:{currin}")
    cq, cc, cr, ct = dtotal["cq"], dtotal["cc"], dtotal["cr"], dtotal["ct"]
    if model_name == "lpkt":
        curitin = dcur["curitin"]
        cit = dtotal["cit"]
    if model_name == "dimkt":
        cursdin = dcur["cursdin"]
        curqdin = dcur["curqdin"]
        csd = dtotal["csd"]
        cqd = dtotal["cqd"]

    nextcin, nextrin = curcin, currin
    import copy
    nextdforget = copy.deepcopy(curdforget)
    ctrues, cpreds = [], []
    for k in range(t, end):
        qin, cin, rin, tin = curqin, curcin, currin, curtin
        # print(f"cin9:{cin}")
        # print(f"rin9:{rin}")
        if model_name == "lpkt":
            itin = curitin
        if model_name == "dimkt":
            sdin = cursdin 
            qdin = curqdin 
        # 输入长度大于200时，截断
        # print("cin: ", cin)
        start = 0
        cinlen = cin.shape[1]
        if cinlen >= maxlen - 1:
            start = cinlen - maxlen + 1
        
        cin, rin = cin[:,start:], rin[:,start:]
        # print(f"cin10:{cin}")
        # print(f"rin10:{rin}")

        if cq.shape[0] > 0:
            qin = qin[:, start:]
        if ct.shape[0] > 0:
            tin = tin[:, start:]
        if model_name == "lpkt":
            itin = itin[:, start:]
        if model_name == "dimkt":
            sdin = sdin[:, start:]
            qdin = qdin[:, start:]
        # print(f"start: {start}, cin: {cin.shape}")
        cout, true = cc.long()[k], cr.long()[k] # 当前预测的是第k个
        qout = None if cq.shape[0] == 0 else cq.long()[k]
        tout = None if ct.shape[0] == 0 else ct.long()[k]
        
        if model_name == "lpkt":
            itout = None if cit.shape[0] == 0 else cit.long()[k]
        if model_name == "dimkt":
            sdout = None if csd.shape[0] == 0 else csd.long()[k]
            qdout = None if cqd.shape[0] == 0 else cqd.long()[k]
        if model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "long_dkt", "mult_dataset_dkt", "mamba_dkt"]:
            y = model(cin.long(), rin.long())
            # print(y)
            pred = y[0][-1][cout.item()]
        if model_name in ["balance_dkt"]:
            y = model(cin.long(), rin.long())
            # print(y)
            pred = y[0][-1][cout.item()]    
        if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
            din = dict()
            for key in curdforget:
                din[key] = curdforget[key][:,start:]
            dcur = dict()
            for key in dforget:
                curd = torch.tensor([[dforget[key][k]]]).long().to(device)
                dcur[key] = torch.cat((din[key][:,1:], curd), axis=1)
            dgaps = dict()
            for key in din:
                dgaps[key] = din[key]
            for key in dcur:
                dgaps["shft_"+key] = dcur[key]
        if model_name in ["atdkt"]: ## need change!
            # create input
            dcurinfos = {"qseqs": qin, "cseqs": cin, "rseqs": rin}
            y = model(dcurinfos)
            pred = y[0][-1][cout.item()]
        elif model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "long_dkt", "mult_dataset_dkt", "mamba_dkt"]:
            y = model(cin.long(), rin.long())
            # print(y)
            pred = y[0][-1][cout.item()]
        elif model_name in ["balance_dkt"]:
            y = model(cin.long(), rin.long())
            # print(y)
            pred = y[0][-1][cout.item()]
        elif model_name == "dkt_forget":
            # y = model(cin.long(), rin.long(), din, dcur)
            y = model(cin.long(), rin.long(), dgaps)
            pred = y[0][-1][cout.item()]
        elif model_name in ["kqn", "sakt"]:
            curc = torch.tensor([[cout.item()]]).to(device)
            cshft = torch.cat((cin[:,1:],curc), axis=1)
            y = model(cin.long(), rin.long(), cshft.long())
            pred = y[0][-1]
        elif model_name == "saint":
            #### 输入有question！
            if qout != None:
                curq = torch.tensor([[qout.item()]]).to(device)
                qin = torch.cat((qin, curq), axis=1)
            curc = torch.tensor([[cout.item()]]).to(device)
            cin = torch.cat((cin, curc), axis=1)
            
            y = model(qin.long(), cin.long(), rin.long())
            pred = y[0][-1]
        elif model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"]:
            if atkt_pad == True:
                oricinlen = cin.shape[1]
                padlen = maxlen-1-oricinlen
                # print(f"padlen: {padlen}, cin: {cin.shape}")
                pad = torch.tensor([0]*(padlen)).unsqueeze(0).to(device)
                # curc = torch.tensor([[cout.item()]]).to(device)
                # cshft = torch.cat((cin[:,1:],curc), axis=1)
                cin = torch.cat((cin, pad), axis=1)
                rin = torch.cat((rin, pad), axis=1)
            y, _ = model(cin.long(), rin.long())
            # print(f"y: {y}")
            if atkt_pad == True:
                # print(f"use idx: {oricinlen-1}")
                pred = y[0][oricinlen-1][cout.item()]
            else:
                pred = y[0][-1][cout.item()]
        elif model_name in ["dkvmn","deep_irt", "skvmn"]:
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[true.item()]]).to(device)
            cin, rin = torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)
            # print(f"cin: {cin.shape}, curc: {curc.shape}")
            # 应该用预测的r更新memory value，但是这里一个知识点一个知识点预测，所以curr不起作用！
            y = model(cin.long(), rin.long())
            pred = y[0][-1]
        elif model_name in ["akt","akt_moe","extrakt","folibikt","fluckt", "robustkt","lefokt_akt", "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx",   "Transformer_template", "balance_akt", "llm", "qwen", "mpllm", "TransformerKT", "multi_dataset_akt"]:  
            #### 输入有question！     
            if qout != None:
                curq = torch.tensor([[qout.item()]]).to(device)
                qin = torch.cat((qin, curq), axis=1)
            # curr不起作用！当前预测不用curr，实际用的历史的也不一定是true，用的是rin，可能是预测，可能是历史
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            cin, rin = torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)

            y, reg_loss = model(cin.long(), rin.long(), qin.long())
            pred = y[0][-1]
        elif model_name in ["dtransformer"]:
            #### 输入有question！     
            if qout != None:
                curq = torch.tensor([[qout.item()]]).to(device)
                qin = torch.cat((qin, curq), axis=1)
            # curr不起作用！当前预测不用curr，实际用的历史的也不一定是true，用的是rin，可能是预测，可能是历史
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            cin, rin = torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)
            output,  *_ = model.predict(cin.long(), rin.long(), qin.long(),1)
            m = nn.Sigmoid()
            y = m(output)
            pred = y[0][-1]
        elif model_name in ["bakt_time", "dbakt"]:
           if qout != None:
               curq = torch.tensor([[qout.item()]]).to(device)
               qinshft = torch.cat((qin[:,1:], curq), axis=1)
           else:
               qin = torch.tensor([[]]).to(device)
               qinshft = torch.tensor([[]]).to(device)
           curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
           cinshft, rinshft = torch.cat((cin[:,1:], curc), axis=1), torch.cat((rin[:,1:], curr), axis=1)
           dcurinfos = {"qseqs": qin, "cseqs": cin, "rseqs": rin, "shft_qseqs": qinshft, "shft_cseqs": cinshft, "shft_rseqs": rinshft}
           
           y = model(dcurinfos, dgaps)
           pred = y[0][-1]
        elif model_name in ["simplekt", "rekt", "stablekt", "sparsekt", "cskt", "ukt", "hcgkt", "abqr"]:
           if qout != None:
               curq = torch.tensor([[qout.item()]]).to(device)
               qinshft = torch.cat((qin[:,1:], curq), axis=1)
           else:
               qin = torch.tensor([[]]).to(device)
               qinshft = torch.tensor([[]]).to(device)
           curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
           cinshft, rinshft = torch.cat((cin[:,1:], curc), axis=1), torch.cat((rin[:,1:], curr), axis=1)
           dcurinfos = {"qseqs": qin, "cseqs": cin, "rseqs": rin, "shft_qseqs": qinshft, "shft_cseqs": cinshft, "shft_rseqs": rinshft}
           
           y = model(dcurinfos)
           pred = y[0][-1]
        elif model_name == "lpkt":
            if itout != None:
                curit = torch.tensor([[itout.item()]]).to(device)
                itin = torch.cat((itin, curit), axis=1)
            curq, curr = torch.tensor([[qout.item()]]).to(device), torch.tensor([[1]]).to(device)
            # curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[true.item()]]).to(device)
            qin, rin = torch.cat((qin, curq), axis=1), torch.cat((rin, curr), axis=1)
            y = model(qin.long(), rin.long(), itin.long())
            # print(f"pred: {y}")
            # label = [1 if x >= 0.5 else 0 for x in y[0]]
            # print(f"pred_labels: {label}")
            pred = y[0][-1]
        elif model_name == "dimkt":
            if sdout != None and qdout != None:
                cursd = torch.tensor([[sdout.item()]]).to(device)
                # sdin = torch.cat((sdin, cursd), axis=1)
                curqd = torch.tensor([[qdout.item()]]).to(device)
                # qdin = torch.cat((qdin, curqd), axis=1)
            curq, curc, curr = torch.tensor([[qout.item()]]).to(device), torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            # qin, cin, rin = torch.cat((qin, curq), axis=1), torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)
            qinshft, cinshft, rinshft, sdinshft, qdinshft = torch.cat((qin[:,1:], curq), axis=1), torch.cat((cin[:,1:], curc), axis=1), torch.cat((rin[:,1:], curr), axis=1), torch.cat((sdin[:,1:], cursd), axis=1), torch.cat((qdin[:,1:], curqd), axis=1)
            # qinshft, cinshft, rinshft, sdinshft, qdinshft = qin[:,1:], cin[:,1:], rin, sdin[:,1:], qdin[:,1:]
            # print(f"qin:{qin.shape}, qinshft:{qinshft.shape}")
            y = model(qin.long(), cin.long(), sdin.long(), qdin.long(), rin.long(), qinshft.long(), cinshft.long(), sdinshft.long(), qdinshft.long())
            pred = y[0][-1]
        elif model_name == "gkt":
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            cin, rin = torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)
            y = model(cin.long(), rin.long())
            # print(f"y.shape is {y.shape},cin shape is {cin.shape}")
            pred = y[0][-1]
        elif model_name in ["hawkes", "hawkes_lstm", "hawkes_mamba", "mamba_hawkes_dkt"]:
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            if tout != None:
                curt = torch.tensor([[tout.item()]]).to(device)
                tin = torch.cat((tin, curt), axis=1)
            else:
                tin = torch.tensor([[]]).to(device)
            if qout != None:
                curq = torch.tensor([[qout.item()]]).to(device)
                qin = torch.cat((qin, curq), axis=1)
            curc, curr = torch.tensor([[cout.item()]]).to(device), torch.tensor([[1]]).to(device)
            cin, rin = torch.cat((cin, curc), axis=1), torch.cat((rin, curr), axis=1)
            #print(f"cin: {cin.shape}, qin: {qin.shape}, tin: {tin.shape}, rin: {rin.shape}")
            y = model(cin.long(), qin.long(), tin.long(), rin.long())
            pred = y[0][-1]
        
        predl = 1 if pred.item() >= 0.5 else 0
        cpred = torch.tensor([[predl]]).to(device)

        nextqin = cq[0:k+1].unsqueeze(0) if cq.shape[0] > 0 else qin
        nexttin = ct[0:k+1].unsqueeze(0) if ct.shape[0] > 0 else tin
        nextcin = cc[0:k+1].unsqueeze(0)
        nextrin = torch.cat((nextrin, cpred), axis=1)### change!!
        if model_name == "lpkt":
            nexttin = ct[0:k+1].unsqueeze(0) if ct.shape[0] > 0 else tin
            nextitin = cit[0:k+1].unsqueeze(0) if cit.shape[0] > 0 else itin
        if model_name == "dimkt":
            nextsdin = csd[0:k+1].unsqueeze(0) if csd.shape[0] > 0 else sdin
            nextqdin = cqd[0:k+1].unsqueeze(0) if cqd.shape[0] > 0 else qdin
        # update nextdforget
        if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
            for key in nextdforget:
                curd = torch.tensor([[dforget[key][k]]]).long().to(device)
                nextdforget[key] = torch.cat((nextdforget[key], curd), axis=1)
        # print(f"bz: {bz}, t: {t}, pred: {pred}, true: {true}")

        # save pred res
        ctrues.append(true.item())
        cpreds.append(pred.item())

        # output
        clist, rlist = cin.squeeze(0).long().tolist()[0:k], rin.squeeze(0).long().tolist()[0:k]
        # print("\t".join([str(idx), str(uid), str(k), str(qidx), str(is_repeat[t:end]), str(len(clist)), str(clist), str(rlist), str(cout.item()), str(true.item()), str(pred.item()), str(predl)]))
        fout.write("\t".join([str(idx), str(uid), str(k), str(qidx), str(is_repeat[t:end]), str(len(clist)), str(clist), str(rlist), str(cout.item()), str(true.item()), str(pred.item()), str(predl)]) + "\n")
    # nextcin, nextrin = nextcin.unsqueeze(0), nextrin.unsqueeze(0)
    if model_name == "lpkt":
        return nextqin, nextcin, nextrin, nexttin, nextitin, nextdforget, ctrues, cpreds
    elif model_name == "dimkt":
        return nextqin, nextcin, nextrin, nexttin, nextsdin, nextqdin, ctrues, cpreds
    else:
        return nextqin, nextcin, nextrin, nexttin, nextdforget, ctrues, cpreds

def save_each_question_res(dcres, dqres, ctrues, cpreds):
    # save res
    high, low = [], []
    for true, pred in zip(ctrues, cpreds):
        dcres["trues"].append(true)
        dcres["preds"].append(pred)
        if pred >= 0.5:
            high.append(pred)
        else:
            low.append(pred)
    cpreds = np.array(cpreds)
    late_mean = np.mean(cpreds)
    correctnum = list(cpreds>=0.5).count(True)
    late_vote = np.mean(high) if correctnum / len(cpreds) >= 0.5 else np.mean(low)
    late_all = np.mean(high) if correctnum == len(cpreds) else np.mean(low)
    assert len(set(ctrues)) == 1
    dqres["trues"].append(dcres["trues"][-1])
    dqres["late_mean"].append(late_mean)
    dqres["late_vote"].append(late_vote)
    dqres["late_all"].append(late_all)
    return late_mean, late_vote, late_all

def cal_predres(dcres, dqres):
    dres = dict()#{"concept": [], "late_mean": [], "late_vote": [], "late_all": []}

    ctrues, cpreds = np.array(dcres["trues"]), np.array(dcres["preds"])
    # print(f"key: concepts, ts.shape: {ctrues.shape}, ps.shape: {cpreds.shape}")
    auc = metrics.roc_auc_score(y_true=ctrues, y_score=cpreds)
    prelabels = (np.asarray(cpreds) >= 0.5).astype(np.int64)
    acc = metrics.accuracy_score(ctrues, prelabels)

    dres["concepts"] = [len(cpreds), auc, acc]

    qtrues = np.array(dqres["trues"])
    for key in dqres:
        if key == "trues":
            continue
        preds = np.array(dqres[key])
        # print(f"key: {key}, ts.shape: {qtrues.shape}, ps.shape: {preds.shape}")
        auc = metrics.roc_auc_score(y_true=qtrues, y_score=preds)
        prelabels = [1 if p >= 0.5 else 0 for p in preds]
        acc = metrics.accuracy_score(qtrues, prelabels)
        dres[key] = [len(preds), auc, acc]
    return dres

def prepare_data(model_name, is_repeat, qidx, dcur, curdforget, dtotal, dforget, t, end, maxlen=200):
    curqin, curcin, currin, curtin = dcur["curqin"], dcur["curcin"], dcur["currin"], dcur["curtin"]
    cq, cc, cr, ct = dtotal["cq"], dtotal["cc"], dtotal["cr"], dtotal["ct"]
    dqshfts, dcshfts, drshfts, dtshfts, dds, ddshfts = [], [], [], [], dict(), dict()
    dqs, dcs, drs, dts = [], [], [], []
    if model_name == "lpkt":
        curitin = dcur["curitin"]
        cit = dtotal["cit"]
        dits, ditshfts = [], []
    elif model_name == "dimkt":
        cursdin, curqdin = dcur["cursdin"],dcur["curqdin"]
        csd, cqd = dtotal["csd"], dtotal["cqd"]
        dsds, dsdshfts, dqds, dqdshfts = [], [], [], []
    qidxs = []
    qstart = qidx-1
    for k in range(t, end):
        if is_repeat[k] == 0:
            qstart += 1
            qidxs.append(qstart)
        else:
            qidxs.append(qstart)
        # get start
        start = 0
        cinlen = curcin.shape[1]
        if cinlen >= maxlen - 1:
            start = cinlen - maxlen + 1

        curc, curr = cc.long()[k], cr.long()[k]
        curc, curr = torch.tensor([[curc.item()]]).to(device), torch.tensor([[curr.item()]]).to(device)
        dcs.append(curcin[:, start:])
        drs.append(currin[:, start:])

        curc, curr = torch.cat((curcin[:, start+1:], curc), axis=1), torch.cat((currin[:, start+1:], curr), axis=1)
        dcshfts.append(curc)
        drshfts.append(curr)
        if cq.shape[0] > 0:
            curq = cq.long()[k]
            curq = torch.tensor([[curq.item()]]).to(device)

            dqs.append(curqin[:, start:])
            curq = torch.cat((curqin[:, start+1:], curq), axis=1)
            dqshfts.append(curq)
        if ct.shape[0] > 0:
            curt = ct.long()[k]
            curt = torch.tensor([[curt.item()]]).to(device)

            dts.append(curtin[:, start:])
            curt = torch.cat((curtin[:, start+1:], curt), axis=1)
            dtshfts.append(curt)
        if model_name == "lpkt":
            if cit.shape[0] > 0:
                curit = cit.long()[k]
                curit = torch.tensor([[curit.item()]]).to(device)

                dits.append(curitin[:, start:])
                curit = torch.cat((curitin[:, start+1:], curit), axis=1)
                ditshfts.append(curit)
        elif model_name == "dimkt":
            cursd = csd.long()[k]
            cursd = torch.tensor([[cursd.item()]]).to(device)
            curqd = cqd.long()[k]
            curqd = torch.tensor([[curqd.item()]]).to(device)

            dsds.append(cursdin[:, start:])
            cursd = torch.cat((cursdin[:, start+1:], cursd), axis=1)
            dsdshfts.append(cursd)

            dqds.append(curqdin[:, start:])
            curqd = torch.cat((curqdin[:, start+1:], curqd), axis=1)
            dqdshfts.append(curqd)     

        d, dshft = dict(), dict()
        if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
            for key in curdforget:
                d[key] = curdforget[key][:,start:]
                dds.setdefault(key, [])
                dds[key].append(d[key])
            for key in dforget:
                curd = torch.tensor([[dforget[key][k]]]).long().to(device)
                dshft[key] = torch.cat((d[key][:,1:], curd), axis=1)
                ddshfts.setdefault(key, [])
                ddshfts[key].append(dshft[key])
        
    finalcs, finalrs = torch.cat(dcs, axis=0), torch.cat(drs, axis=0)
    finalqs, finalqshfts = torch.tensor([]), torch.tensor([])
    finalts, finaltshfts = torch.tensor([]), torch.tensor([]) 
    if cq.shape[0] > 0:
        finalqs = torch.cat(dqs, axis=0)
        finalqshfts = torch.cat(dqshfts, axis=0)
    if ct.shape[0] > 0:
        finalts = torch.cat(dts, axis=0)
        finaltshfts = torch.cat(dtshfts, axis=0)
    finalcshfts, finalrshfts = torch.cat(dcshfts, axis=0), torch.cat(drshfts, axis=0)
    finald, finaldshft = dict(), dict()
    for key in dds:
        finald[key] = torch.cat(dds[key], axis=0)
        finaldshft[key] = torch.cat(ddshfts[key], axis=0)
    # print(f"qidx: {len(qidxs)}, finalqs: {finalqs.shape}, finalcs: {finalcs.shape}, finalrs: {finalrs.shape}")
    # print(f"qidx: {len(qidxs)}, finalqshfts: {finalqshfts.shape}, finalcshfts: {finalcshfts.shape}, finalrshfts: {finalrshfts.shape}")
    if model_name == "lpkt":
        finalits, finalitshfts = torch.tensor([]), torch.tensor([])
        if cit.shape[0] > 0:
            finalits = torch.cat(dits, axis=0)
            finalitshfts = torch.cat(ditshfts, axis=0)
    elif model_name == "dimkt":
        finalsds, finalsdshfts, finalqds, finalqdshfts = torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([])
        finalsds = torch.cat(dsds, axis=0)
        finalsdshfts = torch.cat(dsdshfts, axis=0)
        finalqds = torch.cat(dqds, axis=0)
        finalqdshfts = torch.cat(dqdshfts, axis=0)


    if model_name == "lpkt":
        return qidxs, finalqs, finalcs, finalrs, finalts, finalits, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finalitshfts, finald, finaldshft
    elif model_name == "dimkt":
        return qidxs, finalqs, finalcs, finalrs, finalts, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finalsds, finalsdshfts, finalqds, finalqdshfts, finald, finaldshft
    else:
        return qidxs, finalqs, finalcs, finalrs, finalts, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finald, finaldshft

# def predict_each_group2(curdforget, dforget, is_repeat, qidx, uid, idx, curqin, curcin, currin, model_name, model, t, cq, cc, cr, end, fout, atkt_pad=False, maxlen=200):
def predict_each_group2(dtotal, dcur, dforget, curdforget, is_repeat, qidx, uid, idx, model_name, model, t, end, fout, atkt_pad=False, maxlen=200):
    """not use the predict result
    """
    curqin, curcin, currin, curtin = dcur["curqin"], dcur["curcin"], dcur["currin"], dcur["curtin"]
    cq, cc, cr, ct = dtotal["cq"], dtotal["cc"], dtotal["cr"], dtotal["ct"]
    if model_name == "lpkt":
        cit = dtotal["cit"]
    elif model_name == "dimkt":
        csd = dtotal["csd"]
        cqd = dtotal["cqd"]
    nextcin, nextrin = curcin, currin
    import copy
    nextdforget = copy.deepcopy(curdforget)
    ctrues, cpreds = [], []
    # 以下这些用的是同一个历史,可以并行
    # 不用预测结果
    if model_name == "lpkt":
        qidxs, finalqs, finalcs, finalrs, finalts, finalits, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finalitshfts, finald, finaldshft = prepare_data(model_name, is_repeat, qidx, dcur, curdforget, dtotal, dforget, t, end)
    elif model_name == "dimkt":
        qidxs, finalqs, finalcs, finalrs, finalts, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finalsds, finalsdshfts, finalqds, finalqdshfts, finald, finaldshft = prepare_data(model_name, is_repeat, qidx, dcur, curdforget, dtotal, dforget, t, end)
    else:
        qidxs, finalqs, finalcs, finalrs, finalts, finalqshfts, finalcshfts, finalrshfts, finaltshfts, finald, finaldshft = prepare_data(model_name, is_repeat, qidx, dcur, curdforget, dtotal, dforget, t, end)
    bidx, bz = 0, 128
    while bidx < finalcs.shape[0]:
        curc, curr = finalcs[bidx: bidx+bz], finalrs[bidx: bidx+bz]
        curcshft, currshft = finalcshfts[bidx: bidx+bz], finalrshfts[bidx: bidx+bz]
        curqidxs = qidxs[bidx: bidx+bz]
        curq, curqshft = torch.tensor([[]]), torch.tensor([[]])
        if finalqs.shape[0] > 0:
            curq = finalqs[bidx: bidx+bz]
            curqshft = finalqshfts[bidx: bidx+bz]
        curt, curtshft = torch.tensor([[]]), torch.tensor([[]])
        if finalts.shape[0] > 0:
            curt = finalts[bidx: bidx+bz]
            curtshft = finaltshfts[bidx: bidx+bz]
        curd, curdshft = dict(), dict()
        if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
            for key in finald:
                curd[key] = finald[key][bidx: bidx+bz]
                curdshft[key] = finaldshft[key][bidx: bidx+bz]
        if model_name == "lpkt":
            curit = finalits[bidx: bidx+bz]
            curitshft = finalitshfts[bidx: bidx+bz]
        if model_name == "dimkt":
            cursd = finalsds[bidx: bidx+bz]
            cursdshft = finalsdshfts[bidx: bidx+bz]     
            curqd = finalqds[bidx: bidx+bz]
            curqdshft = finalqdshfts[bidx: bidx+bz]             
        ## start predict
        if model_name == "dimkt":
            ccq = curq
            ccc = curc
            ccr = curr
            cct = curt
        else:
            ccq = torch.cat((curq[:,0:1], curqshft), dim=1)
            ccc = torch.cat((curc[:,0:1], curcshft), dim=1)
            ccr = torch.cat((curr[:,0:1], currshft), dim=1)
            cct = torch.cat((curt[:,0:1], curtshft), dim=1)
        if model_name in ["dkt_forget", "bakt_time", "dbakt"]:
            dgaps = dict()
            for key in curd:
                dgaps[key] = curd[key]
            for key in curdshft:
                dgaps["shft_"+key] = curdshft[key]
        if model_name in ["atdkt"]:
            # y = model(curc.long(), curr.long(), curq.long())
            # y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
            # create input
            dcurinfos = {"qseqs": curq, "cseqs": curc, "rseqs": curr}
            y = model(dcurinfos)
            y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
        elif model_name in ["dkt", "dkt_first_action", "dkt_process", "dkt_confidence", "dkt_option", "dkt_distill", "dkt_transfer", "dkt_profile", "dkt_joint_assist", "dkt_joint_nips", "dkt+", "long_dkt", "mult_dataset_dkt", "mamba_dkt"]:
            y = model(curc.long(), curr.long())
            y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
        elif model_name in ["balance_dkt"]:
            y = model(curc.long(), curr.long())
            y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
        elif model_name in ["dkt_forget"]:
            y = model(curc.long(), curr.long(), dgaps)
            # y = model(curc.long(), curr.long(), curd, curdshft)
            y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
        elif model_name in ["dkvmn","deep_irt", "skvmn"]:
            y = model(ccc.long(), ccr.long())
            y = y[:,1:]
        elif model_name in ["kqn", "sakt"]:
            y = model(curc.long(), curr.long(), curcshft.long())
        elif model_name == "saint":
            y = model(ccq.long(), ccc.long(), curr.long())
            y = y[:, 1:]
        elif model_name in ["akt","akt_moe","extrakt","folibikt", "robustkt", "cakt","fluckt","lefokt_akt",  "akt_vector", "akt_norasch", "akt_mono", "akt_attn", "aktattn_pos", "aktmono_pos", "akt_raschx", "akt_raschy", "aktvec_raschx",   "Transformer_template", "balance_akt", "llm", "qwen", "mpllm", "TransformerKT", "multi_dataset_akt"]:                                
            y, reg_loss = model(ccc.long(), ccr.long(), ccq.long())
            y = y[:,1:]
        elif model_name in ["dtransformer"]:
            y,  *_  = model.predict(ccc.long(), ccr.long(), ccq.long(),True,1)
            m = nn.Sigmoid()
            y = m(y)
            y = y[:,1:]
        elif model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"]:
            # print(f"atkt_pad: {atkt_pad}")
            if atkt_pad == True:
                oricurclen = curc.shape[1]
                padlen = maxlen-1-oricurclen
                # print(f"padlen: {padlen}, curc: {curc.shape}")
                pad = torch.tensor([0]*padlen).unsqueeze(0).expand(curc.shape[0], padlen).to(device)
                curc = torch.cat((curc, pad), axis=1)
                curr = torch.cat((curr, pad), axis=1)
                curcshft = torch.cat((curcshft, pad), axis=1)
            y, _ = model(curc.long(), curr.long())
            y = (y * one_hot(curcshft.long(), model.num_c)).sum(-1)
        elif model_name == "lpkt":
            ccit = torch.cat((curit[:,0:1], curitshft), dim=1)
            y = model(ccq.long(), ccr.long(), ccit.long())
            y = y[:, 1:]
        elif model_name == "dimkt":
            # ccsd = torch.cat((cursd[:,0:1], cursdshft), dim=1)
            # ccqd = torch.cat((curqd[:,0:1], curqdshft), dim=1)
            # print(f"ccqd:{ccqd.shape}")
            ccsd = cursd
            ccqd = curqd
            y = model(ccq.long(),ccc.long(),ccsd.long(),ccqd.long(),ccr.long(),curqshft.long(),curcshft.long(),cursdshft.long(),curqdshft.long())
        elif model_name in ["bakt_time", "dbakt"]:
            dcurinfos = {"qseqs": curq, "cseqs": curc, "rseqs": curr,
                       "shft_qseqs":curqshft,"shft_cseqs":curcshft,"shft_rseqs":currshft}
            # print(f"finald: {finald.keys()}")
            # print(f"dgaps: {dgaps.keys()}")
            y = model(dcurinfos, dgaps)
            y = y[:,1:]
        elif model_name in ["simplekt","stablekt", "sparsekt", "cskt", "ukt", "hcgkt", "abqr"]:
            dcurinfos = {"qseqs": curq, "cseqs": curc, "rseqs": curr,
                       "shft_qseqs":curqshft,"shft_cseqs":curcshft,"shft_rseqs":currshft}
            # print(f"finald: {finald.keys()}")
            # print(f"dgaps: {dgaps.keys()}")
            y = model(dcurinfos)
            y = y[:,1:]
        elif model_name in ["rekt"]:
            dcurinfos = {"qseqs": curq, "cseqs": curc, "rseqs": curr,
                       "shft_qseqs":curqshft,"shft_cseqs":curcshft,"shft_rseqs":currshft}
            y = model(dcurinfos)
        elif model_name == "gkt":
            y = model(ccc.long(), ccr.long())
            # print(f"y: {y}")
            # y = y[:, t-1:t]
        elif model_name in ["hawkes", "hawkes_lstm", "hawkes_mamba", "mamba_hawkes_dkt"]:
            y = model(ccc.long(), ccq.long(), cct.long(), ccr.long())
            pred = y[0][-1]
        if model_name in ["atkt", "atktfix", "mamba_atakt", "mamba_atakt", "at_dkt"] and atkt_pad == True:
            # print(f"use idx: {oricurclen-1}")
            pred = y[:, oricurclen-1].tolist()
            # assert ccr[:, t] == curcshft[:, t-1]
            true = currshft[:, oricurclen-1].tolist()
            # print(true)
            # true = curcshft[:, t-1].tolist()
        else:
            pred = y[:, -1].tolist()
            true = ccr[:, -1].tolist()
        
        # print(f"pred: {len(pred)}, true: {true}")

        # save pred res
        ctrues.extend(true)
        cpreds.extend(pred)

        # output
        
        for i in range(0, curc.shape[0]):
            clist, rlist = curc[i].long().tolist()[0:t], curr[i].long().tolist()[0:t]
            cshftlist, rshftlist = curcshft[i].long().tolist()[0:t], currshft[i].long().tolist()[0:t]
            qidx = curqidxs[i]
            predl = 1 if pred[i] >= 0.5 else 0
            # print("\t".join([str(idx), str(uid), str(bidx+i), str(qidx), str(len(clist)), str(clist), str(rlist), str(cshftlist), str(rshftlist), str(true[i]), str(pred[i]), str(predl)]))
            fout.write("\t".join([str(idx), str(uid), str(bidx+i), str(qidx), str(len(clist)), str(clist), str(rlist), str(cshftlist), str(rshftlist), str(true[i]), str(pred[i]), str(predl)]) + "\n")

        bidx += bz
    return qidxs, ctrues, cpreds

def save_currow_question_res(idx, dcres, dqres, qidxs, ctrues, cpreds, uid, fout):
    # save res
    dqidx = dict()
    # dhigh, dlow = dict(), dict()
    for i in range(0, len(qidxs)):
        true, pred = ctrues[i], cpreds[i]
        qidx = qidxs[i]
        dqidx.setdefault(qidx, {"trues": [], "preds": []})
        dqidx[qidx]["trues"].append(true)
        dqidx[qidx]["preds"].append(pred)

    for qidx in dqidx:
        ctrues, cpreds = dqidx[qidx]["trues"], dqidx[qidx]["preds"]
        late_mean, late_vote, late_all = save_each_question_res(dcres, dqres, ctrues, cpreds)
        # print("\t".join([str(idx), str(uid), str(qidx), str(late_mean), str(late_vote), str(late_all)]))
        fout.write("\t".join([str(idx), str(uid), str(qidx), str(late_mean), str(late_vote), str(late_all)]) + "\n")

