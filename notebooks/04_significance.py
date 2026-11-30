import sys; sys.path.append(".")
import pandas as pd
from src.evaluate import block_bootstrap

p = pd.read_csv("data/predictions_test.csv", parse_dates=["week"])

print("agreement with persistence:",
      dict(zip(["LR", "RF", "MLP"], (p[["LR", "RF", "MLP"]].values == p[["Persistence"]].values).mean(axis=0).round(3))))

rows = []
for m in ["LR", "RF", "MLP"]:
    for ref, metric in [("Persistence", "macro_f1"), ("VIX rule", "trans_recall"), ("VIX rule", "false_alarm")]:
        mean, lo, hi = block_bootstrap(p.y_now, p.y_next, p[m], p[ref], metric=metric)
        rows.append({"model": m, "vs": ref, "metric": metric,
                     "diff": round(mean, 3), "lo": round(lo, 3), "hi": round(hi, 3)})

out = pd.DataFrame(rows)
print(out)
out.to_csv("report/table_diffs.csv", index=False)
