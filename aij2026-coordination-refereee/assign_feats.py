"""
assign_feats.py -- «судьба назначения» для шагов-назначений: что сделал получатель ПОСЛЕ того, как ему передали подзадачу.

Зачем. dropped_handoff = подзадача передана, а дальше тишина. Артефактные признаки (open_handoffs, frac_unresolved)
этого не видят: у ~17% потерянных назначений по подзадаче всё же есть артефакт, а у ~26% clean-ранов есть
назначенные подзадачи без артефакта. Различает «получатель после назначения не сказал про подзадачу ни слова».

Устойчивость к порче телеметрии (≈12% ранов теряют intent/refs):
  * назначение отличаем от «done»-сообщения по ТУРНУ СОЗДАНИЯ АРТЕФАКТА, а не по пустым refs;
  * ключ подзадачи = intent, а при пустом intent -- разбор текста назначения;
  * упоминание подзадачи в чужом сообщении = intent совпал ИЛИ имя подзадачи есть в тексте.
Признаки считаются офлайн из исходного рана, поэтому apply_telemetry_noise (обнуляет cat_intent) на них не влияет.

Использование в build_run_sequence (после того как `order` и `messages` готовы):
    chan, assign_mask = compute_assign_channels(messages, artifacts, order)
    # в цикле по pos: num_feats.append([... 17 прежних ...] + chan[pos].tolist())
    # NUM_NUMERIC_FEATS = 17 + ASSIGN_K
    # в return: "assign_mask": assign_mask.tolist()
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

CHANNELS = ["is_assign", "recv_after_s", "any_after_s", "replied", "gap_first_reply",
            "recv_silent", "recv_after_total", "n_same_s", "art_exists", "art_by_receiver"]
TEXT_CHANNELS = ["acked_txt", "worked_txt"]     # опционально: зависят от формулировок шаблонов, дают лишь ~+0.007 AUC
ASSIGN_K = len(CHANNELS)                        # = 10; с use_text=True будет ASSIGN_K + 2
_ACK = ("accepted", "Got it", "Acknowledged", "Taking ", "Roger", "Confirmed")
_WORK = ("Processing ", "Called ", "Ran ", "Intermediate pass", "in progress", "no blockers")

_ACK = ("accepted", "Got it", "Acknowledged", "Taking ", "Roger", "Confirmed")
_WORK = ("Processing ", "Called ", "Ran ", "Intermediate pass", "in progress", "no blockers")
_ISSUE = [re.compile(p) for p in (r"Assigning (\w+) to ", r"your subtask is (\w+)\.", r"owns (\w+) from this point",
                                  r"Handing (\w+) over to ", r"Task allocation: (\w+) ->", r"take care of (\w+)")]
_SKIP = {"", "finalize", "status", "off_topic", "final_delivery"}


def parse_text_key(text):
    for p in _ISSUE:
        m = p.search(text)
        if m:
            return m.group(1)
    return ""


def compute_assign_channels(messages, artifacts, order, use_text=False):
    """messages: исходный список dict; order: порядок (индексы в messages), как в build_run_sequence.
    Возвращает (chan [n, ASSIGN_K] float32, assign_mask [n] bool) в координатах отсортированных шагов."""
    n = len(order)
    chan = np.zeros((n, ASSIGN_K + (2 if use_text else 0)), np.float32)
    amask = np.zeros(n, bool)
    if n == 0:
        return chan, amask
    seq = [messages[i] for i in order]
    arts = [a for a in artifacts if isinstance(a, dict)]
    art_turns = {a.get("t") for a in arts}
    by_sub = defaultdict(set)
    for a in arts:
        if a.get("subtask"):
            by_sub[a["subtask"]].add(a.get("by"))
    frm = [m.get("from") for m in seq]
    to = [m.get("to") for m in seq]
    txt = [str(m.get("text", "") or "") for m in seq]
    itn = [str(m.get("intent", "") or "") for m in seq]
    last_pos = {}
    for p, f in enumerate(frm):
        last_pos[f] = p
    asg = []
    for p, m in enumerate(seq):
        if str(m.get("type", "")) == "handoff" and frm[p] != to[p] and to[p] and m.get("t") not in art_turns:
            key = itn[p] or parse_text_key(txt[p])
            if key and key not in _SKIP:
                asg.append((p, key))
    same = Counter(k for _, k in asg)
    for p, s in asg:
        w = to[p]
        ment = [q for q in range(p + 1, n) if itn[q] == s or s in txt[q]]
        recv = [q for q in ment if frm[q] == w]
        recv_total = sum(1 for q in range(p + 1, n) if frm[q] == w)
        chan[p, :ASSIGN_K] = [1.0, math.log1p(len(recv)), math.log1p(len(ment)), float(len(recv) > 0),
                   math.log1p(recv[0] - p) if recv else math.log1p(n), float(last_pos.get(w, -1) <= p),
                   math.log1p(recv_total), math.log1p(same[s]), float(s in by_sub), float(w in by_sub.get(s, ()))]
        if use_text:
            chan[p, ASSIGN_K] = float(any(any(k in txt[q] for k in _ACK) for q in recv))
            chan[p, ASSIGN_K + 1] = float(any(any(k in txt[q] for k in _WORK) for q in recv))
        amask[p] = True
    return chan, amask
