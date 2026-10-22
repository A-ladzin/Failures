
import argparse
import ast
import hashlib
import json
import math
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import bisect
import heapq
from transformers import AutoModel,AutoTokenizer
from BGEM3_fixed_pre import BGEM3Fusion
from const import *


def relative_position_bucket(relative_position, num_buckets=32, max_distance=128):
    """T5-style лог-масштабируемое бакетирование знаковой относительной
    дистанции. relative_position: LongTensor произвольной формы.
    Возвращает LongTensor той же формы со значениями в [0, num_buckets)."""
    num_buckets_half = num_buckets // 2
    sign_bucket = (relative_position < 0).long() * num_buckets_half
    n = relative_position.abs()

    max_exact = num_buckets_half // 2
    is_small = n < max_exact
    val_if_large = max_exact + (
        torch.log(n.float() / max_exact + 1e-6)
        / math.log(max(max_distance / max_exact, 1.0 + 1e-6))
        * (num_buckets_half - max_exact)
    ).long()
    val_if_large = torch.clamp(val_if_large, max=num_buckets_half - 1)

    bucket = sign_bucket + torch.where(is_small, n, val_if_large)
    return torch.clamp(bucket, 0, num_buckets - 1)

# --------------------------------------------------------------------------
# Generic utilities
# --------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_json_loads(x, default):
    if x is None:
        return default
    if isinstance(x, (list, dict)):
        return x
    if isinstance(x, float) and math.isnan(x):
        return default
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return default
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return default


def stable_hash(s: str) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest(), 16)


def macro_f1(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def get_list(row, col):
    v = safe_json_loads(row.get(col), [])
    return v if isinstance(v, list) else []


def get_topology(row):
    v = safe_json_loads(row.get("topology"), None)
    if isinstance(v, dict):
        return str(v.get("type", ""))
    return str(row.get("topology", ""))


from assign_feats import compute_assign_channels, ASSIGN_K
def build_run_sequence(row, max_seq_len=256):
    """Turns one run into a (per-step categorical/numeric features, ctx
    features, orig_idx mapping) tuple. Every message is one timestep."""

    agents = get_list(row, "agents")
    role_of = {a.get("id"): a.get("role", "") for a in agents if isinstance(a, dict)}
    row_id = str(row.get("run_id", "") or "")

    shared_state = get_list(row, "shared_state")
    artifacts = get_list(row, "artifacts")
    messages = get_list(row, "messages")
    messages = [m for m in messages if isinstance(m, dict)]

    goal = str(row.get("goal", "") or "")

    # stable sort by t, keeping track of the ORIGINAL message index so
    # fault_turn (which indexes the original message list) stays correct
    order = sorted(range(len(messages)), key=lambda i: (messages[i].get("t", i), i))
    pos_of = {mi: pos for pos, mi in enumerate(order)}
    chan, assign_mask = compute_assign_channels(messages, artifacts, order)

    # ---- NEW: handoff open/resolve tracking, O(n log n), computed over the
    # FULL (pre-truncation) run -- events opened in a later-dropped middle
    # section must still count as "open" for kept tail positions, so this
    # must run before any head+tail truncation, same as si/ai/running_conflicts ----
    response_times_by_key = defaultdict(list)
    for mi2, m2 in enumerate(messages):
        key = (m2.get("from"), str(m2.get("intent", "")))
        t2 = float(m2.get("t", pos_of.get(mi2, mi2)) or 0.0)
        response_times_by_key[key].append(t2)
    for key in response_times_by_key:
        response_times_by_key[key].sort()

    handoff_events = []  # (mi, to_agent, intent, t0)
    for mi, m in enumerate(messages):
        if str(m.get("type", "")) == "handoff" and m.get("from") != m.get("to") and m.get("to"):
            t0 = float(m.get("t", pos_of.get(mi, mi)) or 0.0)
            handoff_events.append((mi, m.get("to"), str(m.get("intent", "")), t0))

    resolution_t = {}
    for mi, to_agent, intent, t0 in handoff_events:
        times = response_times_by_key.get((to_agent, intent), [])
        idx = bisect.bisect_right(times, t0)
        resolution_t[mi] = times[idx] if idx < len(times) else float("inf")

    total_handoffs = len(handoff_events)
    unresolved_at_end = sum(1 for mi, *_ in handoff_events if resolution_t[mi] == float("inf"))
    frac_unresolved = unresolved_at_end / total_handoffs if total_handoffs else 0.0

    sorted_events = sorted((t0, resolution_t[mi]) for mi, _, _, t0 in handoff_events)
    event_ptr = 0
    active_heap = []
    open_handoffs_per_pos = [0] * len(order)
    for pos, mi in enumerate(order):
        t = float(messages[mi].get("t", pos) or 0.0)
        while event_ptr < len(sorted_events) and sorted_events[event_ptr][0] <= t:
            heapq.heappush(active_heap, sorted_events[event_ptr][1])
            event_ptr += 1
        while active_heap and active_heap[0] <= t:
            heapq.heappop(active_heap)
        open_handoffs_per_pos[pos] = len(active_heap)


    state_events = sorted(
        [su for su in shared_state if isinstance(su, dict)],
        key=lambda su: su.get("t", 0))
    art_events = sorted(
        [a for a in artifacts if isinstance(a, dict)],
        key=lambda a: a.get("t", 0))

    key_values_seen = defaultdict(set)
    handoff_from_to_seen = defaultdict(set)
    type_intent_counter = Counter()

    si, ai = 0, 0  # pointers into state_events / art_events
    running_conflicts = 0

    cat_type, cat_intent, cat_tool, cat_from_role, cat_to_role = [], [], [], [], []
    
    num_feats = []
    t_raw = []
    orig_idx = []

    prev_t = None
    prev_type_intent = None

    for pos, mi in enumerate(order):
        m = messages[mi]
        t = float(m.get("t", pos) or 0.0)

        # advance running counters up to time t
        while si < len(state_events) and float(state_events[si].get("t", 0) or 0) <= t:
            su = state_events[si]
            if "key" in su:
                before = len(key_values_seen[su["key"]])
                key_values_seen[su["key"]].add(str(su.get("value")))
                if len(key_values_seen[su["key"]]) > 1 and before <= 1:
                    running_conflicts += 1
            si += 1
        while ai < len(art_events) and float(art_events[ai].get("t", 0) or 0) <= t:
            ai += 1

        mtype = str(m.get("type", ""))
        intent = str(m.get("intent", ""))
        tool = str(m.get("tool", "") or "")
        frm, to = m.get("from"), m.get("to")
        from_role = role_of.get(frm, "")
        to_role = role_of.get(to, "")
        text_len = len(str(m.get("text", "") or ""))
        refs = m.get("refs", []) or []
        refs_count = len(refs) if isinstance(refs, list) else 0

        cur_type_intent = (mtype, intent)
        type_intent_counter[cur_type_intent] += 1
        is_repeat_prev = float(cur_type_intent == prev_type_intent)

        if mtype == "handoff" and frm and to:
            handoff_from_to_seen[frm].add(to)
        mutual_flag = float(
            mtype == "handoff" and frm and to and to in handoff_from_to_seen and frm in handoff_from_to_seen.get(to, set())
        )

        delta_t = 0.0 if prev_t is None else max(0.0, t - prev_t)

        cat_type.append(MSG_TYPE2ID.get(mtype, MSG_TYPE_OOV))
        cat_intent.append(INTENT2ID.get(intent,0))
        cat_tool.append(TOOL2ID.get(tool,0))
        cat_from_role.append(ROLE2ID.get(from_role,0))
        cat_to_role.append(ROLE2ID.get(to_role,0))

        num_feats.append([
            math.log1p(t),
            math.log1p(delta_t), 
            math.log1p(text_len), 
            float(refs_count),
            float(frm == to and frm is not None), 
            is_repeat_prev,
            math.log1p(si), 
            math.log1p(ai), 
            math.log1p(running_conflicts),
            math.log1p(type_intent_counter[cur_type_intent] - 1), 
            mutual_flag,
            math.log1p(open_handoffs_per_pos[pos])   # NEW, 12-й канал
        ]+chan[pos].tolist())

        t_raw.append(t)
        orig_idx.append(mi)

        prev_t = t
        prev_type_intent = cur_type_intent

    total_len = len(order)
    topo = get_topology(row)


    # ================= NEW: agent & artifact entity features =================
    agent_ids_list = [a.get("id") for a in agents if isinstance(a, dict)]
    agent_idx_of = {aid: i for i, aid in enumerate(agent_ids_list)}
    num_agents = len(agent_ids_list)

    agent_role_id, agent_tool_multihot = [], []
    for a in agents:
        if not isinstance(a, dict):
            continue
        agent_role_id.append(ROLE2ID.get(a.get("role", ""), ROLE_OOV))
        mh = [0.0] * len(TOOLS)+[1.]*len(TOOLS)
        for t in (a.get("tools", []) or []):
            tid = TOOL2ID.get(t)
            if tid is not None:
                mh[tid] = 1.0
                mh[tid+len(TOOLS)] = 0.
        agent_tool_multihot.append(mh)

    artifact_ids_list = [a.get("id") for a in artifacts if isinstance(a, dict)]
    artifact_idx_of = {aid: i for i, aid in enumerate(artifact_ids_list)}
    num_artifacts = len(artifact_ids_list)

    artifact_type_id, artifact_subtask_id, artifact_status_id, artifact_t = [], [], [], []

    artifact_type_id, artifact_subtask_id, artifact_status_id, artifact_t = [], [], [], []
    artifact_producer, artifact_hash_local, _hid = [], [], {}
    for a in artifacts:
        if not isinstance(a, dict):
            continue

        artifact_type_id.append(ARTTYPE2ID.get(a.get("type", ""), ARTTYPE_OOV))
        artifact_subtask_id.append(SUBTASK2ID.get(a.get("subtask", ""), SUBTASK_OOV))
        artifact_status_id.append(STATUS2ID.get(a.get("status", ""), STATUS_OOV))
        artifact_t.append(float(a.get("t", 0) or 0.0))
        artifact_producer.append(agent_idx_of.get(a.get("by"), -1))
        h = a.get("hash")
        artifact_hash_local.append(_hid.setdefault(h, len(_hid)) if h else -1)

    seq_len_kept = len(orig_idx)  # число шагов ПОСЛЕ truncation -- та же ось, что у cat_type

    # ---- agent relation (categorical: none/from/to/both) ----
    agent_relation = [[0] * seq_len_kept for _ in range(num_agents)]
    interaction_positions = [[] for _ in range(num_agents)]

    for pos, mi in enumerate(orig_idx):
        m = messages[mi]
        frm, to = m.get("from"), m.get("to")
        fi, ti = agent_idx_of.get(frm), agent_idx_of.get(to)
        if fi is not None and ti is not None and fi == ti:
            agent_relation[fi][pos] = 3  # self-loop: тот же агент from и to
        else:
            if fi is not None:
                agent_relation[fi][pos] = 1
                interaction_positions[fi].append(pos)
            if ti is not None:
                agent_relation[ti][pos] = 2
                interaction_positions[ti].append(pos)
        if fi is not None and fi == ti:
            interaction_positions[fi].append(pos)

    # ---- agent distance: знаковая дистанция до БЛИЖАЙШЕГО взаимодействия
    #      этого агента (from ИЛИ to), независимо от текущего relation ----
    SENTINEL_DIST = 10_000.0  # агент вообще не участвует в (урезанном) окне
    agent_distance = [[0.0] * seq_len_kept for _ in range(num_agents)]
    for ai in range(num_agents):
        positions = sorted(set(interaction_positions[ai]))
        if not positions:
            agent_distance[ai] = [SENTINEL_DIST] * seq_len_kept
            continue
        for pos in range(seq_len_kept):
            nearest = min(positions, key=lambda p: abs(p - pos))
            agent_distance[ai][pos] = float(pos - nearest)  # знак: <0, если ближайшее взаимодействие позже

    # ---- artifact relation (referenced via refs) + distance (по времени создания) ----
    artifact_relation = [[0] * seq_len_kept for _ in range(num_artifacts)]
    artifact_distance = [[0.0] * seq_len_kept for _ in range(num_artifacts)]

    for pos, mi in enumerate(orig_idx):
        m = messages[mi]
        refs = m.get("refs", []) or []
        step_t = float(m.get("t", pos) or 0.0)
        for ref in refs:
            ridx = artifact_idx_of.get(ref)
            if ridx is not None:
                artifact_relation[ridx][pos] = 1
        for ridx in range(num_artifacts):
            artifact_distance[ridx][pos] = step_t - artifact_t[ridx]
        # ============================================================================

    texts = [str(m.get("text", "") or "") for m in messages]
    topoToID = {v:k for  k,v in enumerate(["",'star', 'pipeline', 'mesh', 'hierarchical', 'blackboard'])}

    ctx_feats = [
        math.log1p(unresolved_at_end),   # NEW
        frac_unresolved,                  # NEW
    ]
    topo_idx = topoToID.get(topo,0)
    return {
        "cat_type": cat_type, "cat_intent": cat_intent, "cat_tool": cat_tool,
        "cat_from_role": cat_from_role, "cat_to_role": cat_to_role,
        "num_feats": num_feats, "ctx_feats": ctx_feats,
        "orig_idx": orig_idx, "total_len": total_len,"messages":texts,"goal":goal,
        "agent_role_id": agent_role_id, "agent_tool_multihot": agent_tool_multihot,
        "agent_relation": agent_relation, "agent_distance": agent_distance,
        "artifact_type_id": artifact_type_id, "artifact_subtask_id": artifact_subtask_id,
        "artifact_status_id": artifact_status_id,
        "artifact_relation": artifact_relation, "artifact_distance": artifact_distance,"topo_id":topo_idx,
        "artifact_producer": artifact_producer, "artifact_hash_local": artifact_hash_local,"row_id":row_id,
        "assign_mask": assign_mask.tolist()
    }


    
def measure_noise_profile(rows):
    """Оценивает по САМОМУ train.csv долю runs с потерянной телеметрией
    (empty intent / empty refs) и 3 уровня шума -- вместо произвольных
    вероятностей воспроизводим ту же корруптированность, что уже есть
    в датасете (документированные ~12%, 3 уровня)."""
    per_run_rate = []
    
    for r in rows:
        msgs = [m for m in get_list(r[1], "messages") if isinstance(m, dict)]
        if not msgs:
            continue
        empty_intent = sum(1 for m in msgs if not str(m.get("intent", "")).strip())
        empty_refs = sum(1 for m in msgs if m.get("type") == "handoff" and not (m.get("refs") or []))
        per_run_rate.append((empty_intent + empty_refs) / max(1, 2 * len(msgs)))

    per_run_rate = np.array(per_run_rate)
    noisy_mask = per_run_rate > 0.01
    noisy_rates = per_run_rate[noisy_mask]
    edges = np.quantile(noisy_rates, [1/3, 2/3]) if len(noisy_rates) >= 3 else np.array([0.1, 0.25])

    def level_median(lo, hi):
        m = noisy_rates[(noisy_rates > lo) & (noisy_rates <= hi)]
        return float(np.median(m)) if len(m) else (lo + hi) / 2

    return {
        "p_noisy_run": float(noisy_mask.mean()),  # эмпирически ~0.12
        "level_low": level_median(-1, edges[0]),
        "level_med": level_median(edges[0], edges[1]),
        "level_high": level_median(edges[1], 1.0),
    }


def apply_telemetry_noise(seq, rng, profile, protect_orig_idx=None):
    """Наносит РОВНО тот же тип порчи, что уже встречается в ~12% ранов,
    с частотой из измеренного 3-уровневого распределения."""
    if rng.random() >= profile["p_noisy_run"]:
        return seq  # большинство ранов не трогаем -- сохраняем реальную частоту

    level = rng.choices(
        [profile["level_low"], profile["level_med"], profile["level_high"]],
        weights=[0.5, 0.3, 0.2],
    )[0]

    seq = dict(seq)
    seq["cat_intent"] = list(seq["cat_intent"])
    seq["num_feats"] = [list(r) for r in seq["num_feats"]]
    empty_intent_bucket = 0  # тот же бакет, что и у реально пустого intent
    seq["artifact_relation"] = [list(r) for r in seq["artifact_relation"]]
# в цикле:
    for i in range(len(seq["cat_type"])):
        if protect_orig_idx is not None and seq["orig_idx"][i] == protect_orig_idx:
            continue  # не зануляем телеметрию у самой причины failure
        if rng.random() < level:
            seq["cat_intent"][i] = empty_intent_bucket
        if rng.random() < level:
            seq["num_feats"][i][3] = 0.0  # refs_count -> 0 (индекс 3 в NUM_NUMERIC_FEATS)
            for row in seq["artifact_relation"]:
                row[i] = 0
    return seq



def apply_shift_augmentation(seq, rng, p_lengthen=0.2, p_vocab_dropout=0.15, chatter_len=(3, 8)):
    """Подталкивает train-примеры к режиму shifted-теста (длиннее трасса,
    больше агентов, незнакомая лексика) -- том самом, на котором считается
    Robustness F1."""
    n2 = len(seq["cat_type"])
    if rng.random() < p_vocab_dropout and n2 > 0:
        seq = dict(seq)
        seq["cat_intent"] = list(seq["cat_intent"])
        seq["cat_tool"] = list(seq["cat_tool"])
        for i in range(n2):
            if rng.random() < 0.3:
                seq["cat_intent"][i] = rng.randrange(len(INTENTS))
            if rng.random() < 0.3:
                seq["cat_tool"][i] = rng.randrange(len(TOOLS))

    return seq

def build_step_texts(s, rng, augment, cfg):
    texts = []
    for oi in s["orig_idx"]:
        if oi is None or oi < 0 or oi >= len(s["messages"]):
            texts.append("")  # синтетический/донорский/выброшенный шаг -- у него нет реального текста
            continue
        t = s["messages"][oi]
        texts.append(t)
    return texts



# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
from graph_pe import *
class RunSeqDataset(Dataset):
    def __init__(self, seqs,feats = None, labels=None, fault_turns=None, success=None,augment = False,noise_profile = None,preloaded = None):
        self.seqs = seqs
        self.labels = labels
        self.fault_turns = fault_turns
        self.success = success
        self.feats = feats
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
        self.augment=augment
        self.noise_profile = noise_profile
        self.preloaded = preloaded

        self.text_aug_cfg = dict(
            p_word_dropout=0., p_word_shuffle=0., p_char_noise=0.,
            p_goal_word_dropout=0.,
        )

        self.rng = random.Random(0)
        self._gcache = {}
    def __len__(self):
        return len(self.seqs)


    def _get_graph(self, idx, s):
        
        if not self.augment and idx in self._gcache:
            return self._gcache[idx]
        g = compute_graph_structure(s, rng=self.rng, sign_flip=self.augment)
        if not self.augment:
            self._gcache[idx] = g
        return g

    def __getitem__(self, idx):
        s = self.seqs[idx]
        protect = None
        if self.fault_turns is not None and self.fault_turns[idx] is not None and self.fault_turns[idx] >= 0:
            protect = self.fault_turns[idx]
        
        if self.augment:
            host_label = self.labels[idx] if self.labels is not None else LABEL2ID["clean"]
            s = apply_telemetry_noise(s, self.rng, self.noise_profile, protect_orig_idx=protect)
            s = apply_shift_augmentation(s, self.rng)

        n = len(s["cat_type"])

        step_texts = build_step_texts(s, self.rng, augment = False, cfg = self.text_aug_cfg)

        if step_texts:
            input_ids = self.tokenizer(
                step_texts, return_tensors='pt', padding=True,
            )["input_ids"]
        else:
            input_ids = torch.zeros((n, 2), dtype=torch.long)

        goal_text = s["goal"]

        item = {
            "cat_type": torch.tensor(s["cat_type"], dtype=torch.long),
            "cat_intent": torch.tensor(s["cat_intent"], dtype=torch.long),
            "cat_tool": torch.tensor(s["cat_tool"], dtype=torch.long),
            "cat_from_role": torch.tensor(s["cat_from_role"], dtype=torch.long),
            "cat_to_role": torch.tensor(s["cat_to_role"], dtype=torch.long),
            "num_feats": (
                torch.tensor(s["num_feats"], dtype=torch.float32)
                if s["num_feats"]
                else torch.zeros((0, NUM_NUMERIC_FEATS), dtype=torch.float32)
            ),
            "ctx_feats": torch.tensor(s["ctx_feats"], dtype=torch.float32),
            "mask": torch.ones(n, dtype=torch.bool),
            "orig_idx": torch.tensor(s["orig_idx"], dtype=torch.long),
            "input_ids": input_ids,
            "goal_input_ids":self.tokenizer.encode([goal_text],return_tensors = 'pt',padding=True)[0],"topo_id": torch.tensor([s['topo_id']],dtype = torch.long)
            
        }

        
        if self.preloaded is not None:
            
            item["goal_dense"] = self.preloaded["goal_dense"][idx]
            item["goal_sparse"] = self.preloaded["goal_sparse"][idx]
            item["step_dense"] = self.preloaded["step_dense"][idx]
            item["step_sparse"] = self.preloaded["step_sparse"][idx]

        item["sample_idx"] = torch.tensor(idx, dtype=torch.long)

        n_agents = len(s["agent_role_id"])
        n_arts = len(s["artifact_type_id"])

        item["agent_role_id"] = (torch.tensor(s["agent_role_id"], dtype=torch.long)
                                  if n_agents else torch.zeros(0, dtype=torch.long))
        item["agent_tool_multihot"] = (torch.tensor(s["agent_tool_multihot"], dtype=torch.float32)
                                        if n_agents else torch.zeros((0, len(TOOLS)*2), dtype=torch.float32))
        item["agent_relation"] = (torch.tensor(s["agent_relation"], dtype=torch.long)
                                   if n_agents else torch.zeros((0, n), dtype=torch.long))
        item["agent_distance"] = (torch.tensor(s["agent_distance"], dtype=torch.float32)
                                   if n_agents else torch.zeros((0, n), dtype=torch.float32))
        item["agent_mask"] = torch.ones(n_agents, dtype=torch.bool)

        item["artifact_type_id"] = (torch.tensor(s["artifact_type_id"], dtype=torch.long)
                                     if n_arts else torch.zeros(0, dtype=torch.long))
        item["artifact_subtask_id"] = (torch.tensor(s["artifact_subtask_id"], dtype=torch.long)
                                        if n_arts else torch.zeros(0, dtype=torch.long))
        item["artifact_status_id"] = (torch.tensor(s["artifact_status_id"], dtype=torch.long)
                                       if n_arts else torch.zeros(0, dtype=torch.long))
        item["artifact_relation"] = (torch.tensor(s["artifact_relation"], dtype=torch.long)
                                      if n_arts else torch.zeros((0, n), dtype=torch.long))
        item["artifact_distance"] = (torch.tensor(s["artifact_distance"], dtype=torch.float32)
                                      if n_arts else torch.zeros((0, n), dtype=torch.float32))
        item["artifact_mask"] = torch.ones(n_arts, dtype=torch.bool)


        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.fault_turns is not None:
            ft = self.fault_turns[idx]
            target_pos = -1

            if ft is not None and ft >= 0:
                for pos, oi in enumerate(s["orig_idx"]):
                    if oi == ft:
                        target_pos = pos
                        break

            item["fault_target"] = torch.tensor(
                target_pos,
                dtype=torch.long
            )

        assign_mask = torch.tensor(s["assign_mask"], dtype=torch.bool)
        assign_target = torch.zeros(n)
        tp = int(item["fault_target"]) if "fault_target" in item else -1
        if tp >= 0 and self.labels is not None and self.labels[idx] == LABEL2ID["dropped_handoff"]:
            assign_target[tp] = 1.0
            assign_mask[tp] = True            # положительный пример всегда в маске
        item["assign_mask"], item["assign_target"] = assign_mask, assign_target

        if self.success is not None:
            item["success"] = torch.tensor(
                float(self.success[idx]),
                dtype=torch.float32
            )
        g = self._get_graph(idx, s)

        item.update({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.items()})

        return item
    
def collate_fn(batch):
    max_len = max(max(x["cat_type"].shape[0] for x in batch),1)
    max_seq_len = max(max(x["input_ids"].shape[1] for x in batch),1)
    max_goal_len = max(max(x["goal_input_ids"].shape[0] for x in batch),1)

    def pad_1d(x, pad_value,target_len = max_len):
        return torch.nn.functional.pad(
            x,
            (0, target_len - x.shape[0]),
            value=pad_value,
        )

    def pad_2d(x, pad_value):
        return torch.nn.functional.pad(
            x,
            (0,0,0, max_len - x.shape[0]),
            value=pad_value,
        )

    def pad_2d2d(x, pad_value):
        return torch.nn.functional.pad(
            x,
            (0,max_seq_len-x.shape[1],0, max_len - x.shape[0]),
            value=pad_value,
        )
    
    def pad_num(x):
        return torch.nn.functional.pad(
            x,
            (0, 0, 0, max_len - x.shape[0]),
            value=0.0,
        )



    result = {
        "cat_type": torch.stack([
            pad_1d(x["cat_type"], MSG_TYPE_OOV)
            for x in batch
        ]),

        "cat_intent": torch.stack([
            pad_1d(x["cat_intent"], 0)
            for x in batch
        ]),

        "cat_tool": torch.stack([
            pad_1d(x["cat_tool"], 0)
            for x in batch
        ]),

        "cat_from_role": torch.stack([
            pad_1d(x["cat_from_role"], 0)
            for x in batch
        ]),

        "cat_to_role": torch.stack([
            pad_1d(x["cat_to_role"], 0)
            for x in batch
        ]),

        "num_feats": torch.stack([
            pad_num(x["num_feats"])
            for x in batch
        ]),

        "mask": torch.stack([
            pad_1d(x["mask"], False)
            for x in batch
        ]),

        "orig_idx": torch.stack([
            pad_1d(x["orig_idx"], -1)
            for x in batch
        ]),

        "ctx_feats": torch.stack([
            x["ctx_feats"]
            for x in batch
        ]),
        "goal_input_ids": torch.stack([
            pad_1d(x["goal_input_ids"], 1,target_len=max_goal_len)
            for x in batch
        ]),
        "input_ids": torch.stack([
            pad_2d2d(x["input_ids"], 1)
            for x in batch
        ]),
        "topo_id": torch.stack([
                    x["topo_id"]
                    for x in batch
                ])
    }

    
    if batch[0].get("goal_dense") is not None:
        result["goal_dense"] = torch.stack([x["goal_dense"] for x in batch])
        result["goal_sparse"] = torch.stack([x["goal_sparse"] for x in batch])
        result["step_dense"] = torch.stack([x["step_dense"][:max_len] for x in batch])
        result["step_sparse"] = torch.stack([x["step_sparse"][:max_len] for x in batch])
    else:
        result["goal_dense"] = None


    max_agents = max(max(x["agent_role_id"].shape[0] for x in batch), 1)
    max_arts = max(max(x["artifact_type_id"].shape[0] for x in batch), 1)

    def pad_entity_1d(x, pad_value, target_len):
        return torch.nn.functional.pad(x, (0, target_len - x.shape[0]), value=pad_value)

    def pad_entity_feat2d(x, pad_value, target_entities):
        return torch.nn.functional.pad(x, (0, 0, 0, target_entities - x.shape[0]), value=pad_value)

    def pad_entity_step_matrix(x, pad_value, target_entities, target_steps):
        return torch.nn.functional.pad(
            x, (0, target_steps - x.shape[1], 0, target_entities - x.shape[0]), value=pad_value
        )

    result["agent_role_id"] = torch.stack([pad_entity_1d(x["agent_role_id"], ROLE_OOV, max_agents) for x in batch])
    result["agent_tool_multihot"] = torch.stack([pad_entity_feat2d(x["agent_tool_multihot"], 0.0, max_agents) for x in batch])
    result["agent_relation"] = torch.stack([pad_entity_step_matrix(x["agent_relation"], 0, max_agents, max_len) for x in batch])
    result["agent_distance"] = torch.stack([pad_entity_step_matrix(x["agent_distance"], 10_000.0, max_agents, max_len) for x in batch])
    result["agent_mask"] = torch.stack([pad_entity_1d(x["agent_mask"], False, max_agents) for x in batch])

    result["artifact_type_id"] = torch.stack([pad_entity_1d(x["artifact_type_id"], ARTTYPE_OOV, max_arts) for x in batch])
    result["artifact_subtask_id"] = torch.stack([pad_entity_1d(x["artifact_subtask_id"], SUBTASK_OOV, max_arts) for x in batch])
    result["artifact_status_id"] = torch.stack([pad_entity_1d(x["artifact_status_id"], STATUS_OOV, max_arts) for x in batch])
    result["artifact_relation"] = torch.stack([pad_entity_step_matrix(x["artifact_relation"], 0, max_arts, max_len) for x in batch])
    result["artifact_distance"] = torch.stack([pad_entity_step_matrix(x["artifact_distance"], 10_000.0, max_arts, max_len) for x in batch])
    result["artifact_mask"] = torch.stack([pad_entity_1d(x["artifact_mask"], False, max_arts) for x in batch])

    for key in ("label", "fault_target", "success","sample_idx"):
        if key in batch[0]:
            result[key] = torch.stack([
                x[key] for x in batch
            ])

    def pad_sq(x, v, rows, cols):
        return F.pad(x, (0, cols - x.shape[1], 0, rows - x.shape[0]), value=v)

    st = lambda k: [x[k] for x in batch]
    result["step_from"] = torch.stack([pad_1d(t, -1) for t in st("step_from")])
    result["step_to"] = torch.stack([pad_1d(t, -1) for t in st("step_to")])
    result["step_rel"] = torch.stack([pad_sq(t, 0, max_len, max_len) for t in st("step_rel")])
    result["step_gdist"] = torch.stack([pad_sq(t, N_GD - 1, max_len, max_len) for t in st("step_gdist")])
    result["step_agent_hops"] = torch.stack([pad_sq(t, N_HOP - 1, max_len, max_len) for t in st("step_agent_hops")])
    result["step_rwse"] = torch.stack([pad_num(t) for t in st("step_rwse")])

    result["agent_hops"] = torch.stack([pad_sq(t, N_HOP - 1, max_agents, max_agents) for t in st("agent_hops")])
    result["agent_edge"] = torch.stack([F.pad(t, (0, 0, 0, max_agents - t.shape[0], 0, max_agents - t.shape[0]))
                                        for t in st("agent_edge")])
    result["agent_pe"] = torch.stack([pad_entity_feat2d(t, 0.0, max_agents) for t in st("agent_pe")])
    result["artifact_rel"] = torch.stack([pad_sq(t, 0, max_arts, max_arts) for t in st("artifact_rel")])
    result["agent_artifact_rel"] = torch.stack([pad_sq(t, 0, max_agents, max_arts) for t in st("agent_artifact_rel")])
    result["artifact_producer"] = torch.stack([pad_entity_1d(t, -1, max_arts) for t in st("artifact_producer")])

    result["assign_mask"] = torch.stack([pad_1d(x["assign_mask"], False) for x in batch])
    result["assign_target"] = torch.stack([pad_1d(x["assign_target"], 0.0) for x in batch])
    return result



# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class RelativeEntityStepBias(nn.Module):
    """Комбинированный (relation + distance) additive bias для
    cross-attention между набором сущностей (агенты/артефакты) и
    последовательностью шагов. Возвращает (B, H, E, S)."""

    def __init__(self, num_relations, num_heads, num_dist_buckets=32, max_distance=128):
        super().__init__()
        self.relation_emb = nn.Embedding(num_relations, num_heads)
        self.dist_emb = nn.Embedding(num_dist_buckets, num_heads)
        self.num_dist_buckets = num_dist_buckets
        self.max_distance = max_distance

    def forward(self, relation_ids, distance):
        # relation_ids: (B, E, S) long ; distance: (B, E, S) float (знаковая, произвольного масштаба)
        buckets = relative_position_bucket(
            distance.round().long(), num_buckets=self.num_dist_buckets, max_distance=self.max_distance
        )
        bias = self.relation_emb(relation_ids) + self.dist_emb(buckets)  # (B, E, S, H)
        return bias.permute(0, 3, 1, 2)  # (B, H, E, S)


class EntityStepCrossAttention(nn.Module):
    """Cross-attention с явным additive bias вместо/поверх стандартной
    позиционки. Работает в обе стороны (entity->step и step->entity) --
    направление задаётся тем, что передано как query/key_value."""

    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.gate = nn.Linear(d_model,d_model, bias = False)

    def forward(self, query, key_value, bias, key_padding_mask=None):
        # query: (B, Lq, D) ; key_value: (B, Lk, D) ; bias: (B, H, Lq, Lk) additive
        B, Lq, D = query.shape
        Lk = key_value.shape[1]
        q = self.q_proj(query).view(B, Lq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(B, Lk, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(B, Lk, self.nhead, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.gate(query))

        attn_bias = bias
        if key_padding_mask is not None:
            pad_bias = torch.zeros(B, 1, 1, Lk, device=query.device, dtype=q.dtype)
            pad_bias = pad_bias.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
            attn_bias = attn_bias + pad_bias

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)*gate
        return self.out_proj(out)

NUM_AGENT_RELATIONS = 4      # 0=none, 1=from, 2=to, 3=both (self-loop)
NUM_ARTIFACT_RELATIONS = 2   # 0=not_referenced, 1=referenced
CTX_RELATION_ID = NUM_AGENT_RELATIONS + NUM_ARTIFACT_RELATIONS   # = 6
NUM_ENTITY_RELATIONS = CTX_RELATION_ID + 1                        # = 7


class PlainMultiHeadAttention(nn.Module):
    """Обычное scaled-dot-product self-attention без позиционки -- для
    self-attn ВНУТРИ сущностей (агенты+артефакты образуют неупорядоченное
    множество, не последовательность, поэтому RoPE тут неуместен)."""

    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.gate = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, key_padding_mask=None,extra_bias = None):
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        attn_mask = None

        if key_padding_mask is not None:
            attn_mask = torch.zeros(B, 1, 1, L, device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = q@k.transpose(-1,-2)/(q.shape[-1]**0.5)
        if attn_mask is not None:
            attn+= attn_mask
        attn = torch.softmax(attn,dim=-1)

        if extra_bias is not None:
            eb = extra_bias.to(q.dtype)
            attn = attn*torch.sigmoid(eb)
        out = attn@v
        gate = torch.sigmoid(self.gate(x))
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, L, D)*gate)




class EntityDecoderLayer(nn.Module):
    """Полный decoder-блок для СУЩНОСТЕЙ: self-attn (без позиционки, множество)
    -> cross-attn к шагам (relative bias) -> FF. Pre-LN, residual."""

    def __init__(self, d_model, nhead, dim_ff, dropout=0.1,attn_dropout = 0.1):
        super().__init__()
        self.self_attn = PlainMultiHeadAttention(d_model, nhead, attn_dropout)
        self.cross_attn = EntityStepCrossAttention(d_model, nhead, attn_dropout)
        self.ff = SwiGLUFFN(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, entities, entity_kpm, steps, step_kpm, cross_bias,self_bias = None):
        x = entities
        x = x + self.drop1(self.self_attn(self.norm1(x), key_padding_mask=entity_kpm,extra_bias = self_bias))
        x = x + self.drop2(self.cross_attn(self.norm2(x), steps, cross_bias, key_padding_mask=step_kpm))
        x = x + self.drop3(self.ff(self.norm3(x)))
        return x

class HierarchicalRelativePositionalBias(nn.Module):
    def __init__(self, max_distance: int, num_heads: int,n_bit: int = None):
        super().__init__()
        self.max_distance = max_distance
        if n_bit is None:
            n_bit = math.ceil(math.log2(max_distance))
        self.n_bit = n_bit
        self.num_heads = num_heads
        self.chunk_size = 2 ** n_bit
        
        self.num_coarse_buckets = (2 * max_distance) // self.chunk_size + 1
        
        # 1. Faster Layout: (num_heads, ...) avoids costly .permute().contiguous()
        self.coarse_emb = nn.Parameter(torch.zeros(num_heads, self.num_coarse_buckets))
        self.bit_embs = nn.Parameter(torch.zeros(num_heads, n_bit, 2))
        
        nn.init.kaiming_uniform_(self.coarse_emb, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.bit_embs, a=math.sqrt(5))
        
        # 2. Precompute the structural indices for all possible 1D distances once
        total_distances = 2 * max_distance + 1
        all_dist = torch.arange(total_distances, dtype=torch.long)
        
        coarse_idx = all_dist // self.chunk_size
        remainder = all_dist % self.chunk_size
        
        # Vectorize bit extraction for all distances at once (no loops)
        powers = 2 ** torch.arange(n_bit, dtype=torch.long).unsqueeze(1) # Shape: (n_bit, 1)
        bit_vals = (remainder.unsqueeze(0) // powers) % 2               # Shape: (n_bit, total_distances)
        # Register buffers so they manage device placement automatically
        self.register_buffer("coarse_idx_lut", coarse_idx, persistent=False)
        self.register_buffer("bit_vals_lut", bit_vals, persistent=False)

    def forward(self, q_len: int, k_len: int) -> torch.Tensor:
        device = self.coarse_emb.device
        
        # Step 1: Compute 1D bias representation for all valid distances
        # coarse_bias shape: (num_heads, total_distances)
        coarse_bias = self.coarse_emb[:, self.coarse_idx_lut]
        
        # Advanced indexing to gather bit embeddings without a loop
        # bit_embs shape: (num_heads, n_bit, 2) -> select index 0 or 1 along dim 2 using bit_vals_lut
        # bit_bias shape: (num_heads, n_bit, total_distances)
        head_idx = torch.arange(self.num_heads, device=device).view(-1, 1, 1)
        bit_idx = torch.arange(self.n_bit, device=device).view(1, -1, 1)
        bit_bias = self.bit_embs[head_idx, bit_idx, self.bit_vals_lut.unsqueeze(0)]
        # Sum along the bit dimension: (num_heads, total_distances)
        all_biases = coarse_bias + bit_bias.sum(dim=1)
        # Step 2: Generate 2D relative index grid using quick integer math
        pos_q = torch.arange(q_len, dtype=torch.long, device=device)
        pos_k = torch.arange(k_len, dtype=torch.long, device=device)
        rel_pos = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)
        
        # Clamp and shift to a strictly positive range [0, 2 * max_distance]
        rel_pos = torch.clamp(rel_pos, min=-self.max_distance, max=self.max_distance)
        lut_indices = rel_pos + self.max_distance
        
        # Step 3: Broadcast the 1D bias table into the final 2D shape instantly
        # Result shape: (num_heads, q_len, k_len)
        return all_biases[:, lut_indices]


class StepCtxDecoderLayer(nn.Module):
    """Полный decoder-блок для последовательности (CTX + шаги): RoPE
    self-attn (порядок важен: CTX=позиция 0, шаги=1..S) -> cross-attn к
    декодированным сущностям (relative bias) -> FF. Pre-LN, residual."""
    def __init__(self, d_model, nhead, dim_ff, max_seq_len, dropout=0.1,attn_dropout=0.1):
        super().__init__()
        self.self_attn = RoPEMultiHeadAttention(d_model=d_model, nhead=nhead, max_seq_len=max_seq_len)
        self.cross_attn = EntityStepCrossAttention(d_model, nhead, attn_dropout)
        self.ff = SwiGLUFFN(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, seq, seq_kpm, entities, entity_kpm, cross_bias,self_bias = None):
        x = seq
        x = x + self.drop1(self.self_attn(self.norm1(x), key_padding_mask=seq_kpm,extra_bias = self_bias))
        x = x + self.drop2(self.cross_attn(self.norm2(x), entities, cross_bias, key_padding_mask=entity_kpm))
        x = x + self.drop3(self.ff(self.norm3(x)))
        return x
# ------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        # SwiGLU requires an intermediate hidden dimension that is typically scaled down 
        # to match the parameter count of standard FFNs. Standard practice (like Llama) 
        # uses: intermediate_dim = int(2 * dim_feedforward / 3) 
        # For simplicity, we'll use a single linear layer with 2 * intermediate_dim output.
        self.intermediate_dim = int(2 * d_model / 3)
        
        # Maps d_model to 2 parallel paths of size intermediate_dim
        self.w12 = nn.Linear(d_model, 2 * self.intermediate_dim, bias=False)
        self.w3  = nn.Linear(self.intermediate_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # return self.w2(self.act(self.w1(x)))
        # x shape: (seq_len, batch_size, d_model)
        
        # 1. Project to gated space and split into gate and value paths
        gate, value = self.w12(x).chunk(2, dim=-1)
        
        # 2. SwiGLU formula: Swish(gate) * value
        hidden = F.silu(gate) * value
        
        # 3. Down-project back to d_model and apply dropout
        output = self.w3(hidden)
        return self.dropout(output)


class RoPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, max_seq_len: int = 4096,dropout = 0.1):
        super().__init__()
        self.batch_first = True
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.rel_pos = HierarchicalRelativePositionalBias(64,nhead)
        self.dropout = dropout
        self.gate = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,   # NEW: (B, S), True = pad/ignore
        is_causal: bool = False,
        extra_bias = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)


        pos_bias = self.rel_pos(x.shape[1],x.shape[1]).unsqueeze(0)
        pos_bias[...,0,:] = 0.
        pos_bias[...,0] = 0.
        sdpa_mask = key_padding_mask[:, None, None, :]
        float_mask = torch.zeros_like(sdpa_mask, dtype=pos_bias.dtype)
        float_mask = float_mask.masked_fill(sdpa_mask, float("-inf")) # Shape: [B, 1, 1, k]



        attn_mask = pos_bias + float_mask # Shape: [B, 1, q, k]
    
        attn = q@k.transpose(-1,-2)/(q.shape[-1]**0.5)
        attn+= attn_mask
        attn = torch.softmax(attn,dim=-1)
        if extra_bias is not None:
            attn = attn*torch.sigmoid(extra_bias.to(float_mask.dtype))
        output = attn@v

        gate = torch.sigmoid(self.gate(x))
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)*gate
        return self.out_proj(output)
        # return output


    
class Time2Vec(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        assert out_dim >= 2
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, out_dim - 1)

    def forward(self, t):  # t: (B, S)
        t = t.unsqueeze(-1)
        lin = self.linear(t)
        per = torch.sin(self.periodic(t))
        return torch.cat([lin, per], dim=-1)  # (B, S, out_dim)

class ResidualBlock(nn.Module):
    def __init__(self,d_in,d_h,d_out,dropout):
        super().__init__()
        self.w1 = nn.Linear(d_in,d_h)
        self.w2 = nn.Linear(d_h,d_out)
        self.norm = nn.LayerNorm(d_h)
        self.act = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.shortcut = nn.Linear(d_in,d_out)

    def forward(self,x):
        res = self.shortcut(x)

        h = self.w1(x)
        h = self.norm(h)
        h = self.act(h)
        h = self.dropout1(h)
        h = self.w2(h)
        out = self.dropout2(h)+res

        return out


from transformers.models.t5.modeling_t5 import T5Stack,T5Config
class TimeSeriesTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=6, dim_ff=512,
                 max_seq_len=256, num_classes=7, dropout=0.2,
                 cat_emb_dim=24, t2v_dim=16,attn_dropout = 0.1,sparse_proj_dim=512,base_model_output_dim = BASE_MODEL_DIM,base_model_hidden_dim = BASE_MODEL_DIM):
        super().__init__()
        self.cat_emb_dim = cat_emb_dim
        self.type_emb = nn.Embedding(len(TYPES_OF_MESSAGE), cat_emb_dim)
        self.intent_emb = nn.Embedding(len(INTENTS), cat_emb_dim)
        self.time2vec = Time2Vec(t2v_dim)

        step_in_dim = cat_emb_dim * 5 + t2v_dim
        self.input_proj = nn.Linear(step_in_dim,d_model)
        self.ctx_emb = nn.Parameter(torch.randn(1,1,d_model))

        base_model = AutoModel.from_pretrained(BASE_MODEL_PATH, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
        self.base_model = BGEM3Fusion(base_model,tokenizer,dropout = dropout,sparse_proj_dim = sparse_proj_dim,output_dim=base_model_output_dim,fusion_hidden_dim=base_model_hidden_dim)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.emb_proj = nn.Linear(self.base_model.output_dim,d_model)
        self.emb_norm = nn.LayerNorm(d_model)

        self.goal_proj = nn.Linear(self.base_model.output_dim,d_model)
        self.ctx_norm = nn.LayerNorm(d_model)

        self.cls_head = nn.Linear(d_model, num_classes)
        self.dh_head = nn.Linear(d_model,1)
        self.fault_head = nn.Linear(d_model, 7)
        self.success_head = nn.Linear(d_model, 1)
        self.max_seq_len = max_seq_len
        self.out_norm = nn.LayerNorm(d_model)




        self.role_emb = nn.Embedding(len(ROLES), cat_emb_dim)
        self.tool_emb = nn.Embedding(len(TOOLS)*2, cat_emb_dim)
        self.artifact_type_emb = nn.Embedding(len(TYPES_OF_ART), cat_emb_dim)
        self.artifact_subtask_emb = nn.Embedding(len(SUBTASKS), cat_emb_dim)
        self.artifact_status_emb = nn.Embedding(len(STATUS), cat_emb_dim)

        self.agent_in_proj = nn.Sequential(nn.Linear(cat_emb_dim * 2, d_model),nn.LayerNorm(d_model))
        self.artifact_in_proj = nn.Sequential(nn.Linear(cat_emb_dim * 3, d_model),nn.LayerNorm(d_model))

        self.entity_step_bias = RelativeEntityStepBias(NUM_ENTITY_RELATIONS, nhead)

        n_decoder_layers = 8   # или отдельный явный параметр конструктора
        self.entity_decoder_layers = nn.ModuleList([
            EntityDecoderLayer(d_model, nhead, dim_ff, dropout = dropout,attn_dropout=attn_dropout) for _ in range(n_decoder_layers)
        ])
        self.step_ctx_decoder_layers = nn.ModuleList([
            StepCtxDecoderLayer(d_model, nhead, dim_ff, max_seq_len + 1, dropout = dropout,attn_dropout=attn_dropout) for _ in range(n_decoder_layers)
        ])
        self.d_model = d_model
        self.topo_emb = nn.Embedding(6,self.d_model)

        self.ctx_mlp = nn.Sequential(
                nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model)
            )
        self.num_mlp = nn.Sequential(
                nn.Linear(12+ASSIGN_K, d_model), nn.GELU(), nn.Linear(d_model, d_model)
            )
        self.ctx_fusion = ResidualBlock(d_model*2,d_model*4,d_model,dropout = dropout)
        self.step_fusion = ResidualBlock(d_model*2,d_model*4,d_model,dropout = dropout)
        self.node_pe = GraphNodePE(d_model)
        self.step_graph_bias = StepGraphBias(nhead)
        self.entity_graph_bias = EntityGraphBias(nhead)

        # fault_heads: out_features 6 -> 7 (6 указателей по симптому + логит «потерянное назначение»)
        self.dh_gate = nn.Parameter(torch.zeros(1))       # слияние с логитом dh, на старте не меняет поведения
    def global_mean_pooling(self,transformer_output, mask=None):
        if mask is None:
            return transformer_output.mean(dim=1)
        
        # Correct handling for variable-length sequences to ignore padding
        expanded_mask = mask.unsqueeze(-1).float() # [Batch, SeqLen, 1]
        sum_embeddings = torch.sum(transformer_output * expanded_mask, dim=1)
        token_counts = torch.clamp(expanded_mask.sum(dim=1), min=1.0)
        
        return sum_embeddings / token_counts # [Batch, HiddenDim]
    def forward(self, batch):
        t_raw = batch["num_feats"][:, :, 0]  # log1p(t) reused as the time channel for Time2Vec
        step_in = torch.cat([
            self.type_emb(batch["cat_type"]),
            self.intent_emb(batch["cat_intent"]),
            self.tool_emb(batch["cat_tool"]),
            self.role_emb(batch["cat_from_role"]),
            self.role_emb(batch["cat_to_role"]),
            self.time2vec(t_raw),
            # batch["num_feats"],
        ], dim=-1)

        preloaded = None
        if batch["goal_dense"] is not None:
            preloaded = {"dense":batch["goal_dense"], "sparse":batch["goal_sparse"]}

        goal_hidden_states = self.base_model(batch['goal_input_ids'],preloaded = preloaded)

        input_ids = batch["input_ids"]      # [B, S, L]
        mask = batch["mask"]                # [B, S]

        B, S, L = input_ids.shape

        # Indices of all valid S positions
        batch_idx, seq_idx = mask.nonzero(as_tuple=True)

        # Extract only valid subsequences
        valid_input_ids = input_ids[batch_idx, seq_idx]   # [N_valid, L]

        # Feed only those to transformer

        preloaded = None
        if batch["goal_dense"] is not None:
            valid_dense = batch["step_dense"][batch_idx,seq_idx]
            valid_sparse = batch["step_sparse"][batch_idx,seq_idx]
            preloaded = {"dense":valid_dense, "sparse":valid_sparse}
        
        if valid_input_ids.shape[0] == 0:
            messages_hidden_states = valid_input_ids.new_zeros(
                (0, goal_hidden_states.shape[-1]),
                dtype=goal_hidden_states.dtype,
            )
        else:
            messages_hidden_states = self.base_model(valid_input_ids, preloaded=preloaded)
        # Restore original [B, S, D]
        text_emb = messages_hidden_states.new_zeros(
            B, S, messages_hidden_states.shape[-1]
        )

        text_emb[batch_idx, seq_idx] = messages_hidden_states
        text_repr = self.emb_proj(text_emb).reshape(*batch['input_ids'].shape[:-1],-1)

        goal_emb = self.goal_proj(goal_hidden_states).unsqueeze(1)
        goal_repr = goal_emb


        
        num_emb = self.num_mlp(batch["num_feats"])
        step_in = self.input_proj(step_in)
        step_repr = self.step_fusion(torch.cat([step_in,num_emb],dim=-1))  # (B, S, d)
        step_repr = self.emb_norm(step_repr+text_repr)

        ape = self.node_pe.agents(batch)
        step_repr = step_repr + self.node_pe.steps(batch, ape)
        step_bias = F.pad(self.step_graph_bias(batch), (1, 0, 1, 0))      # строка и столбец CTX = 0


        topo_emb = self.topo_emb(batch['topo_id'])
        ctx_emb = self.ctx_mlp(batch['ctx_feats']).unsqueeze(1)
        ctx_emb = self.ctx_fusion(torch.cat([topo_emb,ctx_emb],dim=-1))
        ctx_repr = self.ctx_norm(ctx_emb+goal_repr)
        x = torch.cat([ctx_repr, step_repr], dim=1)  # (B, S+1, d)

        valid = torch.cat(
            [torch.ones(B, 1, dtype=torch.bool, device=x.device), batch["mask"]], dim=1)

        step_kpm = ~batch["mask"]                         # (B,S)

        agent_entities = self.agent_in_proj(torch.cat([
            self.role_emb(batch["agent_role_id"]),
            (self.tool_emb.weight.unsqueeze(0).unsqueeze(0).expand(B,batch["agent_tool_multihot"].shape[1],len(TOOLS)*2,self.cat_emb_dim)*batch["agent_tool_multihot"].unsqueeze(-1)).mean(dim=-2),
        ], dim=-1))
        artifact_entities = self.artifact_in_proj(torch.cat([
            self.artifact_type_emb(batch["artifact_type_id"]),
            self.artifact_subtask_emb(batch["artifact_subtask_id"]),
            self.artifact_status_emb(batch["artifact_status_id"]),
        ], dim=-1))

        agent_entities = agent_entities + self.node_pe.g_ag * ape
        artifact_entities = artifact_entities + self.node_pe.artifacts(batch, ape)
        ent_bias = self.entity_graph_bias(batch)
        entities = torch.cat([agent_entities, artifact_entities], dim=1)               # (B,E,d)
        entity_kpm = torch.cat([~batch["agent_mask"], ~batch["artifact_mask"]], dim=1)  # (B,E)

        combined_relation = torch.cat([
            batch["agent_relation"], batch["artifact_relation"] + NUM_AGENT_RELATIONS
        ], dim=1)                                                                       # (B,E,S)
        combined_distance = torch.cat([batch["agent_distance"], batch["artifact_distance"]], dim=1)

        entity_step_bias = self.entity_step_bias(combined_relation, combined_distance)  # (B,H,E,S)

        # NaN-guard на полностью замаскированные строки (n=0 шагов / 0 сущностей)
        step_kpm_safe, entity_kpm_safe = step_kpm.clone(), entity_kpm.clone()
        if step_kpm_safe.all(dim=1).any():
            step_kpm_safe[step_kpm_safe.all(dim=1), 0] = False
        if entity_kpm_safe.all(dim=1).any():
            entity_kpm_safe[entity_kpm_safe.all(dim=1), 0] = False

        # ============ STAGE 1: N слоёв, Q=сущности, KV=шаги (KV фиксирован по слоям) ============
        ent = entities
        for layer in self.entity_decoder_layers:
            ent = layer(ent, entity_kpm_safe, step_repr, step_kpm_safe, entity_step_bias,self_bias = ent_bias)
        ent = ent.masked_fill(entity_kpm.unsqueeze(-1), 0.0)

        # ============ STAGE 2: N слоёв, Q=CTX+шаги (RoPE self-attn), KV=декодированные сущности ============
        B, E_ent = step_repr.shape[0], entities.shape[1]
        ctx_relation_ids = torch.full((B, 1, E_ent), CTX_RELATION_ID, dtype=torch.long, device=x.device)
        ctx_distance = torch.zeros((B, 1, E_ent), dtype=torch.float32, device=x.device)
        ctx_bias = self.entity_step_bias(ctx_relation_ids, ctx_distance)         # (B,H,1,E) -- CTX как query
        query_entity_bias = torch.cat(
            [ctx_bias, entity_step_bias.transpose(-1, -2)], dim=2)              # (B,H,S+1,E)

        seq = torch.cat([ctx_repr, step_repr], dim=1)                          # (B,S+1,d)
        # seq=x
        seq_kpm = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=x.device), step_kpm_safe], dim=1)

        for layer in self.step_ctx_decoder_layers:
            seq = layer(seq, seq_kpm, ent, entity_kpm_safe, query_entity_bias,self_bias = step_bias)

        pooled = self.dropout(self.global_mean_pooling(seq,valid))
        pooled = self.out_norm(pooled)

        ctx_out = self.out_norm(seq[:, 0])

        pooled_logits = self.cls_head(pooled)
        dh_logit_ctx = self.dh_head(ctx_out).squeeze(-1)

        logits = pooled_logits.clone()
        logits[:, 1] = dh_logit_ctx
        # 

        # logits = self.cls_head(pooled)
        success_logits = self.success_head(pooled).squeeze(-1)

        fault_logits = self.fault_head(seq)  # (B, S)
    
        return logits, fault_logits, success_logits,valid