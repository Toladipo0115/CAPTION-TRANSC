import numpy as np
from corpus_generator import generate_main_corpus, VOCABULARY
from detectors import run_pipeline, TAU_D, TAU_T

def metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=bool)
    y_pred = np.array(y_pred, dtype=bool)
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)
    tn = np.sum(~y_true & ~y_pred)
    precision = tp / (tp + fp) if (tp + fp) else float('nan')
    recall = tp / (tp + fn) if (tp + fn) else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float('nan')
    acc = (tp + tn) / len(y_true)
    return dict(precision=precision, recall=recall, f1=f1, accuracy=acc, tp=tp, fp=fp, fn=fn, tn=tn)

corpus = generate_main_corpus()

# --- corpus-level descriptive stats vs. paper's reported numbers ---
n_words = [len(v.transcript_words) for v in corpus]
durations = [v.caption_timestamps[-1] - v.caption_timestamps[0] for v in corpus]
vocab_occ = [len(v.vocab_positions) for v in corpus]
regimes_true_drift = {"well": [], "moderate": [], "bad": []}
regimes_true_ter = {"well": [], "moderate": [], "bad": []}

for v in corpus:
    regimes_true_drift[v.regime].append(v.true_drift)
    regimes_true_ter[v.regime].append(v.true_ter)

print("=== Corpus descriptive stats (reconstruction vs. paper) ===")
print(f"n_words: mean={np.mean(n_words):.1f} sd={np.std(n_words):.1f}  (paper: 219.4 / 14.1)")
print(f"duration: mean={np.mean(durations):.1f} sd={np.std(durations):.1f}  (paper: 91.1 / 5.9)")
print(f"vocab occurrences/video: mean={np.mean(vocab_occ):.1f}  (paper: 12.7)")
for k in ["well", "moderate", "bad"]:
    d = regimes_true_drift[k]
    t = regimes_true_ter[k]
    print(f"regime {k}: n={len(d)}  drift mean={np.mean(d):.3f} sd={np.std(d):.3f}  "
          f"TER mean={np.mean(t):.3f}")
print("(paper: well 0.073/0.040 & TER 0.131 | moderate 0.346/0.090 & TER 0.296 "
      "| bad 0.889/0.197 & TER 0.570)")

n_needing_review = sum(v.needs_review_true for v in corpus)
print(f"\nvideos needing review (ground truth): {n_needing_review} / 300  (paper: 155 / 300)")

# --- detector performance vs. paper's reported Table I / term-level numbers ---
y_true = [v.needs_review_true for v in corpus]
y_drift_flag, y_term_flag, y_combined = [], [], []
term_level_tp = term_level_fp = term_level_fn = term_level_tn = 0

for v in corpus:
    d_hat, t_hat, flag_drift, flag_term, s, needs_review_pred = run_pipeline(v, VOCABULARY)
    y_drift_flag.append(flag_drift)
    y_term_flag.append(flag_term)
    y_combined.append(needs_review_pred)
    for pos in v.vocab_positions:
        transcribed = v.transcript_words[pos]
        true_word = v.true_words[pos]
        is_true_error = transcribed != true_word
        min_d = min(__import__("detectors").levenshtein(transcribed, term) for term in VOCABULARY)
        is_flagged = 0 < min_d <= 2
        if is_true_error and is_flagged: term_level_tp += 1
        elif not is_true_error and is_flagged: term_level_fp += 1
        elif is_true_error and not is_flagged: term_level_fn += 1
        else: term_level_tn += 1

print("\n=== Video-level detector performance (reconstruction vs. paper's Table I/II) ===")
print("Combined system:      ", metrics(y_true, y_combined), "  (paper: P0.79 R1.00 F1 0.88 Acc0.86)")
print("Drift detector alone: ", metrics(y_true, y_drift_flag), "  (paper: P1.00 R0.34)")
print("Terminology alone:    ", metrics(y_true, y_term_flag), "  (paper: P0.79 R1.00)")

term_prec = term_level_tp / (term_level_tp + term_level_fp) if (term_level_tp+term_level_fp) else float('nan')
term_rec = term_level_tp / (term_level_tp + term_level_fn) if (term_level_tp+term_level_fn) else float('nan')
term_f1 = 2*term_prec*term_rec/(term_prec+term_rec) if (term_prec+term_rec) else float('nan')
print(f"\nTerm-level (occurrence-level) detector: P={term_prec:.2f} R={term_rec:.2f} F1={term_f1:.2f}  "
      f"(paper: P0.83 R0.99 F1 0.90)")
