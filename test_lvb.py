import os
import json
import re
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.nn.functional import cosine_similarity
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from decord import VideoReader, cpu
from tqdm import tqdm
import clip
from collections import defaultdict

def uniform_cap_indices(indices, cap=128):
    if len(indices) <= cap:
        return indices
    positions = np.linspace(0, len(indices) - 1, cap, dtype=int).tolist()
    return [indices[i] for i in positions]

# --------- 概率读取：取首个生成 token 的 logits 映射到 A/B/C/D ----------
def get_probs(output, tokenizer, op_len):
    if op_len==4:
        if not hasattr(output, "scores") or len(output.scores) == 0:
            return {"A": None, "B": None, "C": None, "D": None}
        logits = output.scores[0].to(torch.float32)

        def one_id(ch):
            ids = tokenizer.encode(ch, add_special_tokens=False)
            return ids[0] if len(ids) > 0 else None

        ids_map = {k: one_id(k) for k in ["A", "B", "C", "D"]}
        picked, keys = [], []
        for k in ["A","B","C","D"]:
            tid = ids_map[k]
            if tid is not None:
                picked.append(logits[0, tid])
                keys.append(k)
        if not picked:
            return {"A": None, "B": None, "C": None, "D": None}

        probs_all = torch.softmax(torch.stack(picked), dim=0).tolist()
        out = {k: None for k in ["A","B","C","D"]}
        for k, p in zip(keys, probs_all):
            out[k] = p
        return out
    elif op_len==5:
        if not hasattr(output, "scores") or len(output.scores) == 0:
            return {"A": None, "B": None, "C": None, "D": None, "E": None}
        logits = output.scores[0].to(torch.float32)

        def one_id(ch):
            ids = tokenizer.encode(ch, add_special_tokens=False)
            return ids[0] if len(ids) > 0 else None

        ids_map = {k: one_id(k) for k in ["A", "B", "C", "D", "E"]}
        picked, keys = [], []
        for k in ["A","B","C","D","E"]:
            tid = ids_map[k]
            if tid is not None:
                picked.append(logits[0, tid])
                keys.append(k)
        if not picked:
            return {"A": None, "B": None, "C": None, "D": None, "E": None}

        probs_all = torch.softmax(torch.stack(picked), dim=0).tolist()
        out = {k: None for k in ["A","B","C","D", "E"]}
        for k, p in zip(keys, probs_all):
            out[k] = p
        return out
    else:
        if not hasattr(output, "scores") or len(output.scores) == 0:
            return {"A": None, "B": None, "C": None}
        logits = output.scores[0].to(torch.float32)

        def one_id(ch):
            ids = tokenizer.encode(ch, add_special_tokens=False)
            return ids[0] if len(ids) > 0 else None

        ids_map = {k: one_id(k) for k in ["A", "B", "C"]}
        picked, keys = [], []
        for k in ["A","B","C"]:
            tid = ids_map[k]
            if tid is not None:
                picked.append(logits[0, tid])
                keys.append(k)
        if not picked:
            return {"A": None, "B": None, "C": None}

        probs_all = torch.softmax(torch.stack(picked), dim=0).tolist()
        out = {k: None for k in ["A","B","C"]}
        for k, p in zip(keys, probs_all):
            out[k] = p
        return out        

# ===================== contiguous k-means =====================
def contiguous_kmeans(X, K, min_len=1):
    X = np.asarray(X, dtype=np.float32)
    T, D = X.shape
    K = max(1, min(int(K), T))
    min_len = max(1, int(min_len))

    Sx  = np.zeros((T+1, D), dtype=np.float32)
    Sxx = np.zeros(T+1, dtype=np.float32)
    Sx[1:]  = np.cumsum(X, axis=0)
    Sxx[1:] = np.cumsum(np.sum(X*X, axis=1))

    seg_cost = np.zeros((T+1, T+1), dtype=np.float32)
    for i in range(1, T+1):
        n = np.arange(1, T - i + 2)
        sum_x  = Sx[i:T+1] - Sx[i-1]
        sum_xx = Sxx[i:T+1] - Sxx[i-1]
        seg_cost[i, i:T+1] = sum_xx - (np.sum(sum_x * sum_x, axis=1) / n)

    INF = 1e30
    dp  = np.full((K+1, T+1), INF, dtype=np.float32)
    prv = np.full((K+1, T+1), -1,  dtype=np.int32)
    dp[0, 0] = 0.0

    for k in range(1, K+1):
        for t in range(k*min_len, T+1):
            p_min = (k-1)*min_len
            p_max = t - min_len
            if p_min > p_max:
                continue
            candidates = dp[k-1, p_min:p_max+1] + seg_cost[p_min+1:t+1, t]
            best_idx = int(np.argmin(candidates))
            dp[k, t]  = candidates[best_idx]
            prv[k, t] = p_min + best_idx

    segments = []
    t = T
    for k in range(K, 0, -1):
        p = prv[k, t]
        if p < 0:
            raise RuntimeError("DP backtrack failed; try smaller K or min_len")
        segments.append((p, t-1))
        t = p
    segments = list(reversed(segments))

    centers = [X[s:e+1].mean(axis=0) for (s,e) in segments]
    centers = np.vstack(centers)
    return segments, centers, float(dp[K, T])

def refine_root_with_segments(roots_dict, best_rep_index, best_all_indices, features_from_best_all, K=4):
    if len(best_all_indices) <= K:
        new_entries = {
            idx: {"feature": features_from_best_all[i], "all_indices": [idx]}
            for i, idx in enumerate(best_all_indices)
        }
    else:
        segs, _, _ = contiguous_kmeans(features_from_best_all, K=K)
        new_entries = {}
        X = features_from_best_all
        X_unit = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        for (s, e) in segs:
            local = list(range(s, e+1))
            c = X[local].mean(axis=0)
            cn = c / (np.linalg.norm(c) + 1e-12)
            sims = X_unit[local] @ cn.reshape(-1, 1)
            j = int(np.argmax(sims))
            rep_idx = best_all_indices[local[j]]
            new_entries[rep_idx] = {
                "feature": X[local[j]],
                "all_indices": [best_all_indices[i] for i in local]
            }

    roots_dict = roots_dict.copy()
    roots_dict.pop(best_rep_index, None)
    roots_dict.update(new_entries)
    return roots_dict

def find_best_matches(roots_dict, q_feat, top_n=1):
    feats = np.stack([v["feature"] for v in roots_dict.values()], axis=0)
    feats = torch.tensor(feats, dtype=torch.float32, device=q_feat.device)
    qv = q_feat if (q_feat.dim()==2 and q_feat.shape[0]==1) else q_feat.unsqueeze(0)
    sims = cosine_similarity(feats, qv, dim=1)
    topk_vals, topk_idx = torch.topk(sims, k=min(top_n, sims.shape[0]))
    rep_keys = list(roots_dict.keys())
    results = []
    for idx in topk_idx.tolist():
        rep_index = rep_keys[idx]
        results.append((rep_index, roots_dict[rep_index]["all_indices"]))
    return results

# ========= 新增：按“≥ ratio × top1”的阈值选根（若为空则回退只取 top1） =========
def find_matches_by_ratio(roots_dict, q_feat, ratio=0.75):
    """
    在 roots_dict 中按与 q_feat 的相似度选根：
    - 先找 top1 相似度 s_max
    - 选取所有相似度 >= ratio * s_max 的根
    - 若结果为空，回退只取 top1
    返回: List[(rep_index, all_indices)]
    """
    feats = np.stack([v["feature"] for v in roots_dict.values()], axis=0)  # [K, D]
    rep_keys = list(roots_dict.keys())
    feats = torch.tensor(feats, dtype=torch.float32, device=q_feat.device)
    qv = q_feat if (q_feat.dim()==2 and q_feat.shape[0]==1) else q_feat.unsqueeze(0)
    sims = cosine_similarity(feats, qv, dim=1)  # [K]

    if sims.numel() == 0:
        return []

    s_max, argmax = torch.max(sims, dim=0)
    thresh = s_max * float(ratio)
    keep_mask = sims >= thresh
    keep_idx = torch.nonzero(keep_mask, as_tuple=False).flatten().tolist()

    if not keep_idx:
        keep_idx = [argmax.item()]  # 回退：至少保留 top1

    results = []
    for i in keep_idx:
        rep_index = rep_keys[i]
        results.append((rep_index, roots_dict[rep_index]["all_indices"]))
    return results

# ===================== Dataset（保留接口；load_frames 改为返回 448×448 的 PIL 列表） =====================
class VideoDataset(Dataset):
    def __init__(self, video_folder, question_file, processor, fps=1):
        self.video_folder = video_folder
        self.questions = json.load(open(question_file, "r"))[::-1]
        self.processor = processor
        self.fps = fps

    def __len__(self):
        return len(self.questions)
    
    def num_to_letter_1based(self, n):
        n = int((n+1))
        return chr(64 + n) if 0 <= n <= 25 else None

    def sample_indices_1fps(self, video_path):
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        avg_fps = max(vr.get_avg_fps(), 1e-6)
        step = max(int(round(avg_fps / self.fps)), 1)
        frame_idx = list(range(0, total, step))
        return frame_idx, total

    def load_frames(self, vr, frame_idx):
        """返回 List[PIL.Image]，统一为 448×448；不做归一化与张量化。"""
        if len(frame_idx) == 0:
            return []
        frame_idx = [min(max(0, i), len(vr)-1) for i in frame_idx]
        frames = vr.get_batch(frame_idx).asnumpy()  # (T, H, W, C) uint8
        pil_frames = []
        for fr in frames:
            img = Image.fromarray(fr)
            if img.mode != "RGB":
                img = img.convert("RGB")
            # 与你之前行为一致：直接拉伸到 448×448（如需不变形可改成 ImageOps.pad）
            img = img.resize((448, 448), Image.BICUBIC)
            # img = ImageOps.pad(img, (448, 448), method=Image.BICUBIC, color=(0,0,0))
            pil_frames.append(img)
        return pil_frames

    def __getitem__(self, idx):
        s = self.questions[idx]
        video_name = s['video_id']
        video_path = None
        for ext in ['.mp4', '.webm', '.avi', '.mov', '.mkv']:
            p = os.path.join(self.video_folder, f"{video_name}{ext}")
            if os.path.exists(p):
                video_path = p
                break

        #frame_idx_1fps, total = self.sample_indices_1fps(video_path)
        return {
            'video_name': video_name,
            'video_path': video_path,
            #'frame_idx': frame_idx_1fps,
            'question': s['question'],
            'question_id': s['id'],
            'options': s['candidates'],
            'answer': self.num_to_letter_1based(s['correct_choice']),
            #'total_frames': total
        }

def collate_fn(batch):
    return batch

def build_qa_prompt(q, options):
    labeled = [f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)]
    letters = ", ".join(chr(65+i) for i in range(len(options)))
    return (
        "Select the best answer to the following multiple-choice question based on the video.\n"
        "Respond with only the letter of the correct option.\n\n"
        f"Question: {q}\n\n" +
        "\n".join(labeled) + f"\n\nAnswer (one of: {letters}):"
    )

def _parse_last_letter(text, num_options):
    allowed = {chr(65+i) for i in range(num_options)}
    cands = re.findall(r'\b([A-H])\b', text.upper())
    for c in reversed(cands):
        if c in allowed:
            return c
    return None

# --------- 生成“陈述句”（仅用于 CLIP 检索，不用于 QA） ----------
def rewrite_question_to_statement(model, processor, frames, question):
    if not frames:
        return question
    sys_prompt = (
        "You will be given several video frames and a question.\n"
        "Rewrite the question as a single concise declarative statement that expresses "
        "the key fact/event to be checked in the frames. Do not ask a question. "
        "Do not include answer choices. Output only the statement."
    )
    user_text = f"Question: {question}\n\nRewrite the question into one declarative statement."
    messages = [{
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": sys_prompt + "\n\n" + user_text}
        ]
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=text, videos=[frames], padding=True, return_tensors="pt", do_resize=False
    ).to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, temperature=0.0)
    in_len = inputs.input_ids.shape[1]
    out = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    stmt = out.splitlines()[0].strip()
    stmt = re.sub(r'^(Statement|Answer|Output)\s*:\s*', '', stmt, flags=re.I)
    stmt = stmt.strip('“”"').rstrip('？?').strip()
    return stmt if stmt else question

# --------- 若不够 confident，向 LLM 要“新的检索句子” ----------
def propose_new_search_sentences(model, processor, frames, prev_sentence, original_question, k=3):
    if not frames:
        return []
    sys_prompt = (
        "You will see several video frames, the original question, and the previous search sentence "
        "that was used to retrieve frames. The model's answer is not yet confident.\n"
        "Propose {k} alternative short declarative search statements that could help retrieve additional "
        "relevant frames to increase confidence. Each statement should focus on visible cues (objects, "
        "actions, scenes, temporal hints). Do not ask a question, do not include options or answers. "
        "Output exactly {k} lines, one statement per line, no numbering or quotes."
    ).format(k=k)
    user_text = (
        f"Original question:\n{original_question}\n\n"
        f"Previous search sentence:\n{prev_sentence}\n\n"
        "Now output the new search statements:"
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": sys_prompt + "\n\n" + user_text}
        ]
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=text, videos=[frames], padding=True, return_tensors="pt", do_resize=False
    ).to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False, temperature=0.0)
    in_len = inputs.input_ids.shape[1]
    raw = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    lines = [re.sub(r'^[\-\*\d\.\)\s]+', '', s).strip('“”" ').rstrip('?？').strip() for s in raw.splitlines()]
    uniq = []
    for s in lines:
        if s and s not in uniq:
            uniq.append(s)
        if len(uniq) >= k:
            break
    return uniq

# ===================== 主流程 =====================
def run_inference(args):
    # VLM
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    # CLIP
    clip_model, _ = clip.load("ViT-B/32", device="cuda")
    clip_model.eval()

    dataset = VideoDataset(args.video_folder, args.question_file, processor, fps=1)
    dataloader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, collate_fn=collate_fn)

    predictions = {}
    total = vote = last = 0

    for batch in tqdm(dataloader):
        sample = batch[0]
        video_name = sample['video_name']
        video_path = sample['video_path']
        question_id = sample['question_id']
        question = sample['question']
        options = sample['options']
        true_answer = sample['answer']
        
        if video_path==None:
            continue

        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        # ===== 读取 leaves(JSON) =====
        try:
            leaves_path = os.path.join(args.leaves_folder, f"{video_name}.json")
        except Exception as e:
            print(video_name)
            continue
        if not os.path.exists(leaves_path):
            print(f"[WARN] leaves json not found: {leaves_path}, skip.")
            continue
        with open(leaves_path, "r", encoding="utf-8") as f:
            leaves_json = json.load(f)

        leaves_idx = sorted([int(k) for k in leaves_json.keys()])
        if len(leaves_idx) == 0:
            print(f"[WARN] {video_name} leaves empty, skip.")
            continue
        X = np.stack([np.array(leaves_json[str(i)], dtype=np.float32) for i in leaves_idx], axis=0)
        X_unit = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

        # ===== 初始 roots：contiguous k-means =====
        K = args.root_k
        segments, _, _ = contiguous_kmeans(X, K=min(K, X.shape[0]), min_len=max(1, int(args.min_len_samples)))
        roots = {}
        for (s0, e0) in segments:
            local = list(range(s0, e0+1))
            c = X[local].mean(axis=0)
            cn = c / (np.linalg.norm(c) + 1e-12)
            sims = X_unit[local] @ cn.reshape(-1, 1)
            j = int(np.argmax(sims))
            rep_idx = leaves_idx[local[j]]
            roots[rep_idx] = {
                "feature": X[local[j]],
                "all_indices": [leaves_idx[i] for i in local]
            }
        roots_indexes = list(roots.keys())

        # ===== 初始检索句子：用 roots 帧 + 原问题 → 陈述句（仅供 CLIP）
        frames_roots = dataset.load_frames(vr, roots_indexes)
        init_stmt = rewrite_question_to_statement(model, processor, frames_roots, question)
        current_query = init_stmt if init_stmt else question
        search_history = [[current_query]]

        # ===== 迭代推理（QA 仍使用“原问题”）=====
        preds, scores, used_idxes = [], [], []
        used_idx = roots_indexes
        for _ in range(args.num_iter):
            used_idx = uniform_cap_indices(used_idx, cap=args.max_frames_per_round)
            used_idxes.append(used_idx)

            # --- 准备帧 ---
            frames = dataset.load_frames(vr, used_idx)

            # --- QA（原问题）---
            prompt_text = build_qa_prompt(question, options)
            messages = [{
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt_text}
                ]
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(
                text=text, videos=[frames], padding=True, return_tensors="pt", do_resize=False
            ).to(model.device)

            with torch.no_grad():
                gen_out = model.generate(
                    **inputs, max_new_tokens=32, do_sample=False, temperature=0.0,
                    return_dict_in_generate=True, output_scores=True
                )

            in_len = inputs.input_ids.shape[1]
            gen_ids_trim = gen_out.sequences[:, in_len:]
            out_text = processor.batch_decode(
                gen_ids_trim, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()

            pred = _parse_last_letter(out_text, len(options))
            preds.append(pred)

            pm = get_probs(gen_out, processor.tokenizer, len(options))
            conf = pm.get(pred) if pred is not None else 0.0
            scores.append(conf)
            # 早停
            if conf is not None and conf >= args.break_hi:
                break

            # === 置信度不足：基于“当前帧 + 当前检索句子”生成新的检索句子，并用 CLIP 扩展 roots ===
            new_queries = propose_new_search_sentences(
                model, processor, frames,
                prev_sentence=current_query,
                original_question=question,
                k=args.query_per_round
            )
            if not new_queries:
                new_queries = [current_query]
            search_history.append(new_queries)

            # --------- 并列扩展：先在 roots 的快照上找匹配，再一次性 refine ----------
            roots_snapshot = {k: {"feature": v["feature"].copy(),
                                  "all_indices": list(v["all_indices"])}
                              for k, v in roots.items()}

            # 预先算好所有 query 的 CLIP 向量
            q_feats = []
            for qtxt in new_queries:
                with torch.no_grad():
                    q_tokens = clip.tokenize(qtxt, truncate=True).to('cuda')
                    q_feats.append(clip_model.encode_text(q_tokens)[0])  # [D]

            # 收集：同一个 root 可能被多个 query 选中，合并其候选帧（阈值=ratio×top1）
            root_to_indices = defaultdict(list)
            selected_rep_indices = set()
            for qv in q_feats:
                matches = find_matches_by_ratio(roots_snapshot, qv, ratio=args.select_ratio)
                for rep_index, all_idx in matches:
                    selected_rep_indices.add(rep_index)
                    valid = [idx for idx in all_idx if str(idx) in leaves_json]
                    if valid:
                        root_to_indices[rep_index].extend(valid)

            # 去重并统一 refine
            for rep_idx in sorted(selected_rep_indices):
                cand = root_to_indices.get(rep_idx, [])
                if not cand:
                    continue
                seen, uniq = set(), []
                for i in cand:
                    if i not in seen:
                        seen.add(i)
                        uniq.append(i)
                feats = np.stack([np.array(leaves_json[str(i)], dtype=np.float32) for i in uniq], axis=0)
                roots = refine_root_with_segments(roots, rep_idx, uniq, feats, K=args.refine_k)

            # 下一轮检索句子：第一条新句子
            current_query = new_queries[0]
            used_idx = sorted(list(roots.keys()))
            if len(used_idx) == 0:
                break
        # ===== 统计 =====
        if preds and preds[-1] == true_answer.upper():
            last += 1
        if preds:
            majority = max(set([p for p in preds if p is not None]), key=preds.count, default=None)
            if majority == true_answer.upper():
                vote += 1
        total += 1

        predictions[question_id] = {
            'preds': preds,
            'scores': scores,
            'gt': true_answer,
            'used_idx': used_idxes,
            'search_history': search_history,
            'init_stmt_for_clip': init_stmt
        }
        print(f"[{video_name}] LastAcc={last/total:.4f}  VoteAcc={vote/total:.4f}")

    # 保存结果
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions for {len(predictions)} questions -> {args.output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_folder', default='./datasets/LongVideoBench/videos/')
    parser.add_argument('--question_file', default='./datasets/LongVideoBench/lvb_val.json')

    parser.add_argument('--leaves_folder', default='./data_process/lvb_feature_2fps/')
    parser.add_argument('--root_k', type=int, default=64)
    parser.add_argument('--num_iter', type=int, default=5)
    parser.add_argument('--select_ratio', type=float, default=0.75)

    parser.add_argument('--query_per_round', type=int, default=1)
    parser.add_argument('--refine_k', type=int, default=4)
    parser.add_argument('--break_hi', type=float, default=0.90)
    parser.add_argument('--min_len_samples', type=int, default=1)
    parser.add_argument('--max_frames_per_round', type=int, default=128, help='每轮送入模型的最多帧数，超过则均匀抽样')

    parser.add_argument('--output_file', default='./results/lvb_qwen_round_64.json')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--top_n', type=int, default=2)  # 不再使用，但保留以兼容旧参数
    args = parser.parse_args()

    run_inference(args)

