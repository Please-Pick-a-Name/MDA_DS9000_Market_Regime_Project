import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from src.config import SEED

CALM, STRESSED = 0, [1, 2]

def evaluate(y_now, y_next, y_pred):
    """All metrics for one model. y_now = this week's regime, y_next = truth, y_pred = prediction."""
    y_now, y_next, y_pred = (np.asarray(a) for a in (y_now, y_next, y_pred))
    turn = (y_now == CALM) & np.isin(y_next, STRESSED)   # calm -> stressed transitions
    stay = (y_now == CALM) & (y_next == CALM)            # calm weeks that stay calm
    return {
        "accuracy": accuracy_score(y_next, y_pred),
        "macro_f1": f1_score(y_next, y_pred, average="macro", zero_division=0),
        "trans_recall": np.isin(y_pred[turn], STRESSED).mean() if turn.any() else np.nan,
        "false_alarm": np.isin(y_pred[stay], STRESSED).mean() if stay.any() else np.nan,
        "n_transitions": int(turn.sum()),
    }

def block_bootstrap(y_now, y_next, pred, pred_ref=None, metric="macro_f1", block=8, B=2000, seed=SEED):
    """95% CI of a metric (or of metric(pred) - metric(pred_ref)), resampling 8-week blocks."""
    y_now, y_next, pred = map(np.asarray, (y_now, y_next, pred))
    rng, n = np.random.default_rng(seed), len(y_next)
    stats = []
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        i = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        s = evaluate(y_now[i], y_next[i], pred[i])[metric]
        if pred_ref is not None:
            s -= evaluate(y_now[i], y_next[i], np.asarray(pred_ref)[i])[metric]
        stats.append(s)
    return np.nanmean(stats), *np.nanpercentile(stats, [2.5, 97.5])
