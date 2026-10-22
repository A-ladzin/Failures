# ============================================================================
# graph_pe.py  --  вставить в solution.py ПОСЛЕ констант (нужны MSG_TYPE2ID,
# INTENTS, INTENT2ID, SUBTASK2ID) и ДО Dataset / моделей.
# ============================================================================
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from const import *
try:
    from scipy.sparse.csgraph import shortest_path as _sp
except ImportError:          # scipy нет -> медленный, но рабочий Флойд-Уоршелл
    _sp = None

HANDOFF_ID = MSG_TYPE2ID["handoff"]
STATUS_INTENT_ID = INTENT2ID["status"]
COPY_STATUS_ID = STATUS2ID["copy"]

# intent-id -> subtask-id (по имени), чтобы связать handoff с артефактом
INTENT2SUBTASK = np.zeros(len(INTENTS), np.int64)
for _name, _i in INTENT2ID.items():
    if _name and _name in SUBTASK2ID:
        INTENT2SUBTASK[_i] = SUBTASK2ID[_name]

HOP_CAP, GD_CAP = 6, 8
N_HOP, N_GD = HOP_CAP + 2, GD_CAP + 2        # последний индекс = "недостижимо / паддинг"
N_STEP_BITS, N_ART_BITS = 8, 7
K_LAP, K_RW, K_STEP_RW = 4, 6, 4
K_AGENT_PE = K_LAP + K_RW


# ---------------------------------------------------------------- numpy-часть
def all_pairs_hops(adj, cap):
    """Кратчайшие расстояния (в рёбрах) на неориентированном графе, обрезка cap+1."""
    N = adj.shape[0]
    if N == 0:
        return np.zeros((0, 0), np.int64)
    if _sp is not None:
        d = _sp(adj.astype(np.float64), method="D", directed=False, unweighted=True)
    else:
        d = np.where(adj, 1.0, np.inf)
        np.fill_diagonal(d, 0.0)
        for k in range(N):
            d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
    d = np.where(np.isfinite(d), d, cap + 1)
    return np.minimum(d, cap + 1).astype(np.int64)


def lap_rwse(adj, k_lap, k_rw):
    """[LapPE(k_lap) | RWSE(k_rw)] для каждой вершины. RWSE = return-probability
    за k шагов случайного блуждания (инвариантна к знаку/базису, в отличие от LapPE)."""
    N = adj.shape[0]
    out = np.zeros((N, k_lap + k_rw), np.float32)
    if N == 0:
        return out
    a = adj.astype(np.float64)
    deg = a.sum(1)
    P = a / np.maximum(deg, 1)[:, None]
    Pk = np.eye(N)
    for k in range(k_rw):
        Pk = Pk @ P
        out[:, k_lap + k] = np.diag(Pk)
    if k_lap > 0:
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1))
        L = np.eye(N) - dinv[:, None] * a * dinv[None, :]
        _, v = np.linalg.eigh(L)
        v = v[:, 1:1 + k_lap]
        out[:, :v.shape[1]] = v
    return out


def _pack(bits):
    out = np.zeros(bits[0].shape, np.uint8)
    for k, b in enumerate(bits):
        out |= (b.astype(np.uint8) << k)
    return out


def compute_graph_structure(s, rng=None, sign_flip=False):
    """Всё считается ТОЛЬКО из тензоров, которые аугментации уже держат
    синхронными с шагами (agent_relation, artifact_relation, cat_intent...),
    поэтому apply_telemetry_noise / apply_shift_augmentation править не нужно
    (кроме одной строки про artifact_relation, см. патч)."""
    n = len(s["cat_type"]); A = len(s["agent_role_id"]); R = len(s["artifact_type_id"])
    ext = A                                           # виртуальный узел "user / неизвестно"
    arel = np.asarray(s["agent_relation"], np.int64).reshape(A, n)
    rrel = np.asarray(s["artifact_relation"], np.int64).reshape(R, n)
    rdist = np.asarray(s["artifact_distance"], np.float64).reshape(R, n)
    intent = np.asarray(s["cat_intent"], np.int64)
    mtype = np.asarray(s["cat_type"], np.int64)
    sub = np.asarray(s["artifact_subtask_id"], np.int64)
    typ = np.asarray(s["artifact_type_id"], np.int64)
    ast = np.asarray(s["artifact_status_id"], np.int64)
    prod = np.asarray(s["artifact_producer"], np.int64)
    ahash = np.asarray(s["artifact_hash_local"], np.int64)
    ar = np.arange(n)

    # ---- отправитель / получатель каждого шага (из agent_relation: 1=from, 2=to, 3=оба)
    def pick(m):
        return np.where(m.any(0), m.argmax(0), ext) if A else np.full(n, ext)
    frm = pick((arel == 1) | (arel == 3))
    to = pick((arel == 2) | (arel == 3))
    frm_l, to_l = frm.tolist(), to.tolist()

    # ---- шаг создания артефакта = шаг с нулевой distance
    art_create = np.abs(rdist).argmin(1) if (R and n) else np.zeros(R, np.int64)
    pvalid = (prod >= 0) & (prod < A)

    # ---- handoff -> разрешение ЧЕРЕЗ АРТЕФАКТ (тот же критерий, что open_handoffs)
    resolve = np.full(n, -1, np.int64)
    hs = np.where((mtype == HANDOFF_ID) & (frm != to) & (to != ext) & (intent > 0))[0]
    for h in hs.tolist():
        st = INTENT2SUBTASK[intent[h]]
        if st:
            cand = art_create[(sub == st) & (art_create >= h)]
            if cand.size:
                resolve[h] = cand.min()

    # ---- reply-parent: последний шаг, адресованный отправителю текущего
    parent = np.full(n, -1, np.int64)
    last_recv = {}
    for p in range(n):
        if frm_l[p] != ext and frm_l[p] in last_recv:
            parent[p] = last_recv[frm_l[p]]
        if to_l[p] != ext:
            last_recv[to_l[p]] = p

    # ---- нить subtask'а: соседние шаги с одним intent (кроме generic 'status')
    thr = np.zeros((n, n), bool)
    last = {}
    for p in range(n):
        k = int(intent[p])
        if k > 0 and k != STATUS_INTENT_ID:
            if k in last:
                thr[p, last[k]] = True
            last[k] = p

    # ---- кто потребляет артефакт
    ref = rrel == 1
    involved = np.zeros((A + 1, n), bool)
    involved[frm, ar] = True
    involved[to, ar] = True
    ref_nc = ref.copy()
    if R and n:
        ref_nc[np.arange(R), art_create] = False
    cons = (ref_nc.astype(np.float32) @ involved[:A].T.astype(np.float32)) > 0      # (R, A)
    if R and n:
        rc = to[art_create]
        ok = rc < A
        cons[np.where(ok)[0], rc[ok]] = True
    cons[np.where(pvalid)[0], prod[pvalid]] = False

    # ---- агент <-> артефакт: 0 none, 1 producer, 2 consumer
    aa = np.zeros((A, R), np.uint8)
    aa[cons.T] = 2
    aa[prod[pvalid], np.where(pvalid)[0]] = 1

    # ---- артефакт <-> артефакт (7 бит)
    same = lambda v: v[:, None] == v[None, :]
    b_early = art_create[:, None] < art_create[None, :]
    cons_pj = np.zeros((R, R), bool)
    cons_pj[:, pvalid] = cons[:, prod[pvalid]]
    art_rel = _pack([
        same(sub) & (sub[:, None] > 0),             # тот же subtask
        same(typ) & (typ[:, None] > 0),             # тот же тип
        same(prod) & (prod[:, None] >= 0),          # тот же автор
        same(ahash) & (ahash[:, None] >= 0),        # ТОТ ЖЕ hash (прямой сигнал duplicated_work)
        b_early,                                    # i создан раньше j
        cons_pj & b_early,                          # lineage: автор j использовал i раньше
        # настоящий дубль: тот же hash, РАЗНЫЕ авторы, оба не 'copy' (копии оркестратора -- норма)
        same(ahash) & (ahash[:, None] >= 0) & ~same(prod) & (ast[:, None] != COPY_STATUS_ID) & (ast[None, :] != COPY_STATUS_ID),
    ])

    # ---- граф агентов (кто с кем реально общался)
    N = A + 1
    Cmsg = np.zeros((N, N)); np.add.at(Cmsg, (frm, to), 1.0)
    hm = mtype == HANDOFF_ID
    Cho = np.zeros((N, N)); np.add.at(Cho, (frm[hm], to[hm]), 1.0)
    adj = (Cmsg + Cmsg.T) > 0
    np.fill_diagonal(adj, False)
    hops = all_pairs_hops(adj, HOP_CAP)
    ag_pe = lap_rwse(adj[:A, :A], K_LAP, K_RW)
    if sign_flip and rng is not None and A:         # знак собственных векторов неопределён
        ag_pe[:, :K_LAP] *= np.array([rng.choice((-1.0, 1.0)) for _ in range(K_LAP)], np.float32)
    ag_edge = np.stack([np.log1p(Cmsg), np.log1p(Cho)], -1)[:A, :A].astype(np.float32)

    # ---- шаг <-> шаг: 8 бит взаимодействия
    fi, fj, ti, tj = frm[:, None], frm[None, :], to[:, None], to[None, :]
    ri = ref.astype(np.int32)
    hh = np.where(resolve >= 0)[0]
    Lnk = np.zeros((n, n), bool); Lnk[hh, resolve[hh]] = True
    step_rel = _pack([
        fi == fj,                                          # тот же отправитель
        ti == tj,                                          # тот же адресат
        (fi == tj) & (fi != ext),                          # i отправлен тем, кому адресован j
        (ti == fj) & (ti != ext),                          # i адресован отправителю j
        ((fi == fj) & (ti == tj)) | ((fi == tj) & (ti == fj)),   # та же пара агентов
        (ri.T @ ri) > 0,                                   # общий артефакт в refs
        (intent[:, None] == intent[None, :]) & (intent[:, None] > 0),   # тот же intent
        Lnk | Lnk.T,                                       # handoff <-> шаг создания его артефакта
    ])

    # ---- граф шагов -> кратчайшие пути
    S = np.zeros((n, n), bool)
    pp = np.where(parent >= 0)[0]; S[pp, parent[pp]] = True
    S[hh, resolve[hh]] = True
    if R and n:
        rr, pq = np.where(ref); S[pq, art_create[rr]] = True
    S |= thr
    S |= S.T
    np.fill_diagonal(S, False)
    step_gd = all_pairs_hops(S, GD_CAP)
    step_rwse = lap_rwse(S, 0, K_STEP_RW)

    return dict(
        step_from=np.where(frm == ext, -1, frm).astype(np.int64),
        step_to=np.where(to == ext, -1, to).astype(np.int64),
        step_rel=step_rel,
        step_gdist=step_gd.astype(np.uint8),
        step_agent_hops=hops[np.ix_(frm, frm)].astype(np.uint8),
        step_rwse=step_rwse,
        agent_hops=hops[:A, :A].astype(np.uint8),
        agent_edge=ag_edge,
        agent_pe=ag_pe,
        artifact_rel=art_rel,
        agent_artifact_rel=aa,
        artifact_producer=np.where(pvalid, prod, -1).astype(np.int64),
    )


# ---------------------------------------------------------------- torch-часть
class StepGraphBias(nn.Module):
    """(B,H,S,S) аддитивный bias в логиты self-attention по шагам.
    Временную дистанцию НЕ дублируем: её уже даёт HierarchicalRelativePositionalBias."""
    def __init__(self, n_heads):
        super().__init__()
        self.rel = nn.Embedding(1 << N_STEP_BITS, n_heads)
        self.gd = nn.Embedding(N_GD, n_heads)
        self.hop = nn.Embedding(N_HOP, n_heads)
        for e in (self.rel, self.gd, self.hop):
            nn.init.zeros_(e.weight)                 # старт == прежняя модель

    def forward(self, b):
        x = (self.rel(b["step_rel"].long()) + self.gd(b["step_gdist"].long())
             + self.hop(b["step_agent_hops"].long()))
        return x.permute(0, 3, 1, 2)


class EntityGraphBias(nn.Module):
    """(B,H,E,E), E = A + R, порядок как в torch.cat([agents, artifacts]).
    Блоки: агент-агент | агент-артефакт ; артефакт-агент | артефакт-артефакт."""
    def __init__(self, n_heads):
        super().__init__()
        self.hop = nn.Embedding(N_HOP, n_heads)
        self.edge = nn.Linear(2, n_heads)
        self.art = nn.Embedding(1 << N_ART_BITS, n_heads)
        self.aa = nn.Embedding(3, n_heads)
        self.aa_rev = nn.Embedding(3, n_heads)
        for m in (self.hop, self.art, self.aa, self.aa_rev):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.edge.weight); nn.init.zeros_(self.edge.bias)

    def forward(self, b):
        aa_ = b["agent_artifact_rel"].long()
        ag = (self.hop(b["agent_hops"].long()) + self.edge(b["agent_edge"])).permute(0, 3, 1, 2)
        rr = self.art(b["artifact_rel"].long()).permute(0, 3, 1, 2)
        a2r = self.aa(aa_).permute(0, 3, 1, 2)                              # (B,H,A,R)
        r2a = self.aa_rev(aa_).permute(0, 3, 2, 1)                          # (B,H,R,A)
        return torch.cat([torch.cat([ag, a2r], -1), torch.cat([r2a, rr], -1)], -2)


class GraphNodePE(nn.Module):
    """Узловой PE: LapPE+RWSE агента -> токен агента; PE артефакта = PE его автора;
    PE шага = f(PE отправителя, PE получателя) + RWSE шага в графе шагов.
    Каждый вклад умножен на скаляр-гейт, инициализированный нулём (ReZero):
    на старте модель идентична прежней, а градиент до гейта доходит."""
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.agent = nn.Sequential(nn.Linear(K_AGENT_PE, d), nn.GELU(), nn.Linear(d, d))
        self.ext = nn.Parameter(torch.zeros(d))
        self.step_mix = nn.Linear(2 * d, d)
        self.step_rw = nn.Linear(K_STEP_RW, d)
        self.g_ag = nn.Parameter(torch.zeros(1))
        self.g_st = nn.Parameter(torch.zeros(1))
        self.g_ar = nn.Parameter(torch.zeros(1))

    def agents(self, b):                                  # (B,A,d), без гейта
        return self.agent(b["agent_pe"]) * b["agent_mask"].unsqueeze(-1)

    def _gather(self, ape, idx):
        e = ape.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, self.d))
        return torch.where((idx < 0).unsqueeze(-1), self.ext.to(e.dtype), e)

    def steps(self, b, ape):
        x = self.step_mix(torch.cat([self._gather(ape, b["step_from"]),
                                     self._gather(ape, b["step_to"])], -1)) + self.step_rw(b["step_rwse"])
        return self.g_st * x * b["mask"].unsqueeze(-1)

    def artifacts(self, b, ape):
        return self.g_ar * self._gather(ape, b["artifact_producer"]) * b["artifact_mask"].unsqueeze(-1)
