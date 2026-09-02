import numpy as np
from corpus_generator import generate_drift_dominant_corpus, VOCABULARY
from detectors import run_pipeline

def metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=bool)
    y_pred = np.array(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if (tp + fp) else float('nan')
    recall = tp / (tp + fn) if (tp + fn) else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float('nan')
    acc = (tp + tn) / len(y_true)
    return dict(precision=round(precision,3), recall=round(recall,3), f1=round(f1,3),
                accuracy=round(acc,3), tp=tp, fp=fp, fn=fn, tn=tn)

corpus = generate_drift_dominant_corpus(n_positive=150, n_negative=150)

true_drifts = [v.true_drift for v in corpus]
true_ters = [v.true_ter for v in corpus]
print(f"Drift-dominant subset: n={len(corpus)}")
print(f"true_drift: mean={np.mean(true_drifts):.3f} min={np.min(true_drifts):.3f} max={np.max(true_drifts):.3f}")
print(f"true_ter:   mean={np.mean(true_ters):.3f} max={np.max(true_ters):.3f}  (kept at generic/baseline rate)")

y_true = [v.needs_review_true for v in corpus]
y_drift_flag, y_term_flag, y_combined = [], [], []

for v in corpus:
    d_hat, t_hat, flag_drift, flag_term, s, needs_review_pred = run_pipeline(v, VOCABULARY)
    y_drift_flag.append(flag_drift)
    y_term_flag.append(flag_term)
    y_combined.append(needs_review_pred)

n_pos = sum(y_true)
print(f"\nground-truth positives (needing review): {n_pos} / {len(corpus)}")

print("\n=== Drift-dominant stress test: detector performance ===")
print("Terminology detector alone:", metrics(y_true, y_term_flag))
print("Timing-drift detector alone:", metrics(y_true, y_drift_flag))
print("Combined system:            ", metrics(y_true, y_combined))

# recall the terminology detector alone would have missed, that the drift detector recovers
term_missed = [i for i in range(len(corpus)) if y_true[i] and not y_term_flag[i]]
drift_recovers = sum(1 for i in term_missed if y_drift_flag[i])
print(f"\nOf {len(term_missed)} true positives the terminology detector alone would miss, "
      f"the timing-drift detector independently recovers {drift_recovers} "
      f"({100*drift_recovers/len(term_missed):.1f}%).")
