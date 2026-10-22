"""
priority_loss.py -- лосс, устойчивый к вторичным аномалиям.

Идея. Метка = корневая причина = симптом с НАИВЫСШИМ приоритетом среди присутствующих:
    dropped_handoff > duplicated_work > deadlock > conflict > goal_drift > runaway_loop > clean
Значит, метка c говорит про каждый симптом k ровно одно из трёх:
    k == c        -> присутствует
    k выше c      -> ОТСУТСТВУЕТ (иначе корнем был бы он)
    k ниже c      -> НЕИЗВЕСТНО (это и есть вторичные аномалии)
clean -> все симптомы отсутствуют.

Softmax-CE трактует «неизвестно» как «отрицательный пример»: в ране с корнем dropped_handoff и
петлёй внутри он учит гасить признаки петли -- те же признаки, что нужны для runaway_loop.
Здесь неизвестное маскируется:  loss = sum_k known_k * BCE(s_k, [k==c]).
Это ровно -log P(c) для распределения «первый сработавший симптом в порядке приоритета»:
    P(c=k) = p_k * prod_{j выше k}(1-p_j),   P(clean) = prod_j (1-p_j).
Порядок LABELS[1:] уже совпадает с порядком приоритета.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LABELS = ["clean", "dropped_handoff", "duplicated_work", "deadlock", "conflict", "goal_drift", "runaway_loop"]
N_SYM = 6


def known_and_target(y):
    """y: (B,) индексы по LABELS. Возвращает (known (B,6) bool, target (B,6) float)."""
    k = torch.arange(1, N_SYM + 1, device=y.device)[None, :]
    yy = y[:, None]
    return (yy == 0) | (k <= yy), (k == yy).float()


def priority_nll(sym_logits, y, pos_weight=None, class_weight=None, reduction="mean"):
    """sym_logits: (B,6) логиты ПРИСУТСТВИЯ симптомов в порядке приоритета.
    Если у вас 7-логитная голова: priority_nll(logits[:, 1:], y) -- нулевой логит просто не используется."""
    known, tgt = known_and_target(y)
    l = F.binary_cross_entropy_with_logits(sym_logits.float(), tgt, reduction="none", pos_weight=pos_weight)
    l = (l * known).sum(1)
    if class_weight is not None:
        l = l * class_weight[y]
    return l.mean() if reduction == "mean" else l


def class_logprobs(sym_logits):
    """(B,7) лог-вероятности классов в порядке LABELS; exp суммируется в 1."""
    s = sym_logits.float()
    ln = F.logsigmoid(-s)                              # log(1-p_k)
    before = ln.cumsum(-1) - ln                        # sum_{j выше k} log(1-p_j)
    return torch.cat([ln.sum(-1, keepdim=True), F.logsigmoid(s) + before], -1)


def decode_argmax(sym_logits):
    return class_logprobs(sym_logits).argmax(-1)


def decode_threshold(sym_logits, thr=0.5):
    """Первый (по приоритету) симптом с p>=thr, иначе clean. thr: число или тензор (6,)."""
    hit = sym_logits.sigmoid() >= thr
    first = hit.float().argmax(1) + 1
    return torch.where(hit.any(1), first, torch.zeros_like(first))


def macro_f1_np(y, p, k=7):
    cm = np.bincount(np.asarray(y, np.int64) * k + np.asarray(p, np.int64), minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.nanmean(np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)))


def tune_thresholds(sym_logits, y, grid=np.linspace(0.1, 0.9, 17), sweeps=2):
    """Покоординатный подбор порогов под macro-F1. Подбирайте на одной половине val, проверяйте на другой."""
    thr = np.full(N_SYM, 0.5)
    yy = np.asarray(y)
    for _ in range(sweeps):
        for k in range(N_SYM):
            best = (-1.0, thr[k])
            for g in grid:
                t = thr.copy(); t[k] = g
                f = macro_f1_np(yy, decode_threshold(sym_logits, torch.tensor(t, dtype=torch.float32)).cpu().numpy())
                if f > best[0]:
                    best = (f, g)
            thr[k] = best[1]
    return thr


def symptom_matrix(sym_logits, y):
    """Диагностика (7x6): средняя p(симптом k) по рану с меткой c. Ниже диагонали (симптомы ВЫШЕ корня)
    должны быть ~0; выше диагонали -- это то, как модель видит вторичные аномалии (они не размечены)."""
    p = sym_logits.sigmoid().detach().cpu().numpy(); yy = np.asarray(y)
    return np.stack([p[yy == c].mean(0) if (yy == c).any() else np.full(N_SYM, np.nan) for c in range(7)])


# ---------------------------------------------------------------- указатель fault_turn
def pointer_loss(ptr_logits, fault_target, y, step_mask):
    """ptr_logits: (B,S,6) -- ПО ГОЛОВЕ НА СИМПТОМ (fault_head = Linear(d, 6), срез [:,1:] от CTX).
    Учится только голова корневого класса, поэтому шаги вторичных аномалий не штрафуются:
    они принадлежат другим головам, которым в этом ране метки нет."""
    has = (fault_target >= 0) & (y > 0)
    if not has.any():
        return ptr_logits.sum() * 0.0
    lg = ptr_logits[has].gather(-1, (y[has] - 1)[:, None, None].expand(-1, ptr_logits.shape[1], 1)).squeeze(-1)
    lg = lg.float().masked_fill(~step_mask[has], float("-inf"))
    return F.cross_entropy(lg, fault_target[has])


def decode_pointer(ptr_logits, step_mask, sym_logits=None, pred=None):
    """Позиция корневого шага: голова предсказанного класса (или смесь голов по P(класс))."""
    lg = ptr_logits.float().masked_fill(~step_mask[..., None], float("-inf"))
    if sym_logits is not None:
        w = class_logprobs(sym_logits).exp()[:, 1:]                       # (B,6)
        mix = (lg.softmax(1).nan_to_num() * w[:, None, :]).sum(-1)
        return mix.argmax(1)
    return lg.gather(-1, (pred.clamp(min=1) - 1)[:, None, None].expand(-1, lg.shape[1], 1)).squeeze(-1).argmax(1)


# ---------------------------------------------------------------- аугментация сплайсингом
def spliced_label(host, donor):
    """Метка после вставки фрагмента донора в хост. Если донор выше по приоритету, корень МЕНЯЕТСЯ:
    сохранять метку хоста (как в SecondaryFailureSplicer) значит самим вносить шум в разметку."""
    if host == 0: return donor
    if donor == 0: return host
    return min(host, donor)


# ---------------------------------------------------------------- вспомогательная голова: «потерянное назначение»
def assign_agg(step_logit, assign_mask, absent_logit=-10.0):
    """Run-level логит «в ране есть потерянное назначение» = максимум по шагам-назначениям. Без меток --
    используется и в assign_loss, и на инференсе. Ран без назначений получает absent_logit."""
    x = step_logit.float()
    m = assign_mask.bool()
    agg = x.masked_fill(~m, -1e4).amax(1)
    return torch.where(m.any(1), agg, torch.full_like(agg, absent_logit))


def assign_loss(step_logit, assign_mask, assign_target, label, pos_weight=5.0, absent_logit=-10.0):
    """Пошаговая голова «этот шаг -- потерянное назначение», обучаемая на ВСЕХ шагах-назначениях ВСЕХ ранов.

    step_logit    (B,S)  логит на каждом шаге (канал 6 fault_heads, без позиции CTX)
    assign_mask   (B,S)  bool: шаги-назначения (assign_feats); у dh-ранов fault-шаг в маске принудительно
    assign_target (B,S)  1 на fault-шаге dh-рана, иначе 0
    label         (B,)   индекс класса по LABELS

    Две части: (1) step-BCE по шагам маски -- отрицательные примеры включают недоставленные назначения
    в clean-ранах (именно они дают ложные dh); (2) run-level MIL: максимум логита по назначениям должен быть
    высоким тогда и только тогда, когда label == dropped_handoff. Статус dh известен у КАЖДОГО рана
    (dh -- высший приоритет), поэтому run-level цель никогда не «неизвестна».
    Возвращает (loss, agg): agg (B,) -- run-level логит dh (для fuse_dh)."""
    x = step_logit.float()
    m = assign_mask.bool()
    pw = x.new_tensor(pos_weight)
    if assign_target is not None:
        l = F.binary_cross_entropy_with_logits(x, assign_target.float(), reduction="none", pos_weight=pw)
        l_step = (l * m).sum() / m.sum().clamp(min=1)
    else:
        l_step = 0
    agg = assign_agg(x, m, absent_logit)
    l_run = F.binary_cross_entropy_with_logits(agg, (label == 1).float())
    return l_step + l_run, agg


def fuse_dh(sym_logits, agg, gate):
    """Добавить run-level доказательство потерянного назначения к логиту симптома dropped_handoff.
    gate -- обучаемый скаляр (nn.Parameter, init 0): на старте поведение не меняется."""
    out = sym_logits.clone()
    out[:, 0] = out[:, 0] + gate * agg.clamp(-10.0, 10.0)
    return out

def priority_margin_loss(sym_logits, y, margin=0.05, reduction="mean"):
    """
    Margin loss непосредственно на декодированных class probabilities.

    y:
        (B,) целевой индекс класса 0..6.

    Требует:
        log P(y) >= max_{c != y} log P(c) + margin

    margin задаётся в log-probability space.

    Например:
        margin=0.05 -> P(y) >= exp(0.05) * P(other)
                    ~= 1.051 * P(other)

        margin=0.10 -> ~= 1.105 * P(other)
        margin=0.20 -> ~= 1.221 * P(other)
    """
    log_probs = class_logprobs(sym_logits)  # (B, 7)

    target_logp = log_probs.gather(
        1, y[:, None]
    ).squeeze(1)

    # Исключаем target из конкурентов
    other_logp = log_probs.clone()
    other_logp.scatter_(
        1,
        y[:, None],
        float("-inf"),
    )

    hardest_other = other_logp.max(dim=1).values

    loss = F.relu(
        margin - target_logp + hardest_other
    )

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        return loss
