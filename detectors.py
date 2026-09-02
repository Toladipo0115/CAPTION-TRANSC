"""
Detector implementations reconstructed from the paper's own formal specification:
  - Section IV.D "Mathematical Formulation" (Eq. 1-4)
  - Section IV.E "Algorithm" (Algorithm 1)

This is a from-specification reimplementation, NOT the original benchmark codebase
(the original .py scripts referenced in the paper's Reproducibility section were not
available). It exists solely to run the drift-dominant stress-test ablation requested
as a follow-up to the paper's honest ablation-study finding. Any results generated
with this code must be disclosed as coming from a separate implementation.
"""
from dataclasses import dataclass
from typing import List
import numpy as np

TAU_D = 0.5   # synchronization tolerance (seconds), per Eq. 1 / Section III
TAU_T = 0.20  # terminology error-rate tolerance, per Eq. 1 / Section III
EDIT_DIST_MAX = 2  # near-miss window per Algorithm 1, line 8: 0 < d <= 2


def levenshtein(a: str, b: str) -> int:
    """Classical DP edit distance, per Section IV.C (Terminology Near-Miss Detector)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


@dataclass
class VideoRecord:
    video_id: int
    caption_timestamps: np.ndarray      # c_1..c_n
    vad_onsets: np.ndarray              # v_1..v_n (independent, audio-derived)
    vocab_positions: List[int]          # indices into transcript that are vocab-term occurrences
    transcript_words: List[str]         # w_1..w_n as transcribed (post-substitution)
    true_words: List[str]               # ground-truth words at each position
    true_drift: float                   # D(v), ground truth, known only to the generator
    true_ter: float                     # TER(v), ground truth, known only to the generator
    needs_review_true: bool             # y_v per Eq. 1
    regime: str = ""                    # generation regime label (bookkeeping only)


def timing_drift_estimate(rec: VideoRecord) -> float:
    """D_hat = median_i |c_i - v_i|  (Eq. 2)."""
    return float(np.median(np.abs(rec.caption_timestamps - rec.vad_onsets)))


def terminology_error_estimate(rec: VideoRecord, vocabulary: List[str]) -> float:
    """
    T_hat_ER = (1/k) * sum_j 1[0 < editdist(w_tj, vocab) <= 2]  (Eq. 3)
    Computed only over caption positions that are vocabulary-term locations,
    per Section IV.C / Algorithm 1 lines 6-11.
    """
    k = len(rec.vocab_positions)
    if k == 0:
        return 0.0
    errors = 0
    for pos in rec.vocab_positions:
        word = rec.transcript_words[pos]
        min_d = min(levenshtein(word, term) for term in vocabulary)
        if 0 < min_d <= EDIT_DIST_MAX:
            errors += 1
    return errors / k


def run_pipeline(rec: VideoRecord, vocabulary: List[str]):
    """Algorithm 1, per video. Returns (D_hat, T_hat_ER, flag_drift, flag_term, S, needs_review_pred)."""
    d_hat = timing_drift_estimate(rec)
    t_hat = terminology_error_estimate(rec, vocabulary)
    flag_drift = d_hat > TAU_D
    flag_term = t_hat > TAU_T
    s = (d_hat / TAU_D) + (t_hat / TAU_T)
    needs_review_pred = flag_drift or flag_term
    return d_hat, t_hat, flag_drift, flag_term, s, needs_review_pred
