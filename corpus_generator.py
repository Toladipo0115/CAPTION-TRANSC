"""
Synthetic caption-corpus generator reconstructed from the paper's Section V
("Experimental Setup") description:

  - ~220 words/video, ~91s duration, three drift regimes
    (well-synchronized / moderately drifted / badly drifted)
  - 30-term discipline vocabulary spanning biology, chemistry, mathematics,
    computer science; ~12.7 vocabulary occurrences per video
  - caption timestamps = true onset + per-video systematic offset + per-word jitter
  - VAD reference = true onset + small independent noise
  - discipline-vocabulary substitution rate elevated relative to generic words,
    regime-dependent, reflecting reported ASR degradation on domain vocabulary
  - ground truth: y_v = 1[D(v) > 0.5s OR TER(v) > 0.20]  (Eq. 1)

This is a from-specification reconstruction, not the original generator script.
It adds one new generation mode ("drift_dominant") not present in the original
paper: severe timing drift injected while vocabulary substitution stays at the
generic (non-elevated) rate, i.e. accurate technical terms. This isolates the
failure mode the terminology detector cannot observe, per the ablation
discussion in Section VI.A.
"""
import random
import numpy as np
from detectors import VideoRecord, TAU_D, TAU_T

GENERIC_WORDS = [
    "the", "and", "of", "to", "in", "is", "that", "we", "this", "for",
    "as", "with", "on", "are", "it", "be", "can", "have", "which", "or",
    "an", "at", "from", "by", "these", "will", "was", "so", "if", "then",
    "when", "some", "each", "you", "but", "not", "into", "than", "also", "used",
]

VOCABULARY = [
    # biology
    "mitochondria", "photosynthesis", "homeostasis", "chromosome", "phenotype",
    "enzyme", "cytoplasm", "ribosome",
    # chemistry
    "stoichiometry", "electronegativity", "isomer", "catalyst", "equilibrium",
    "titration", "covalent",
    # mathematics
    "eigenvalue", "derivative", "polynomial", "asymptote", "matrix",
    "logarithm", "vector",
    # computer science
    "algorithm", "polymorphism", "recursion", "heuristic", "concurrency",
    "hashing", "compiler", "bytecode",
]
assert len(VOCABULARY) == 30

WORDS_PER_VIDEO_MEAN, WORDS_PER_VIDEO_SD = 219.4, 14.1
WORD_DUR = 91.1 / 219.4  # ~0.415 s/word, from reported mean duration / mean word count
VOCAB_OCC_MEAN = 12.7

# Regime-level per-video systematic offset scale (seconds), calibrated so that
# median|offset+jitter| across a regime matches the paper's reported true-drift
# means/SDs (well 0.073/0.040, moderate 0.346/0.090, bad 0.889/0.197).
REGIME_PARAMS = {
    "well":     dict(offset_scale=0.055, jitter_sd=0.025, term_sub_rate=0.131, weight=157/300),
    "moderate": dict(offset_scale=0.29,  jitter_sd=0.05,  term_sub_rate=0.296, weight=92/300),
    "bad":      dict(offset_scale=0.80,  jitter_sd=0.09,  term_sub_rate=0.570, weight=51/300),
}
GENERIC_SUB_RATE = 0.03  # low baseline substitution rate for non-vocabulary words
VAD_NOISE_SD = 0.012     # small, independent-of-caption VAD timing noise


def _near_miss(word: str, rng: random.Random) -> str:
    """Produce a word within edit distance 1-2 of `word` (a plausible ASR substitution)."""
    w = list(word)
    n_edits = rng.choice([1, 1, 2])  # mostly single-character substitutions
    for _ in range(n_edits):
        if not w:
            break
        i = rng.randrange(len(w))
        op = rng.choice(["sub", "del", "ins"])
        if op == "sub":
            w[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        elif op == "del" and len(w) > 1:
            del w[i]
        else:
            w.insert(i, rng.choice("abcdefghijklmnopqrstuvwxyz"))
    return "".join(w)


def generate_video(video_id: int, regime: str, rng: random.Random, np_rng: np.random.Generator,
                    mode: str = "main") -> VideoRecord:
    """
    mode="main": faithful reconstruction of the paper's Section V corpus
                 (elevated substitution on discipline vocabulary, per regime).
    mode="drift_dominant": new stress-test mode. Timing drift is drawn from the
                 requested (severe) regime, but vocabulary substitution uses the
                 GENERIC baseline rate for ALL words, including vocabulary terms,
                 so technical terminology stays accurate.
    """
    params = REGIME_PARAMS[regime]
    n_words = max(20, int(round(np_rng.normal(WORDS_PER_VIDEO_MEAN, WORDS_PER_VIDEO_SD))))

    true_onsets = np.array([i * WORD_DUR for i in range(n_words)])

    n_vocab_occ = max(1, int(round(np_rng.poisson(VOCAB_OCC_MEAN))))
    n_vocab_occ = min(n_vocab_occ, n_words)
    vocab_positions = sorted(rng.sample(range(n_words), n_vocab_occ))

    true_words = []
    vpos_set = set(vocab_positions)
    for i in range(n_words):
        if i in vpos_set:
            true_words.append(rng.choice(VOCABULARY))
        else:
            true_words.append(rng.choice(GENERIC_WORDS))

    # --- terminology substitution ---
    term_sub_rate = GENERIC_SUB_RATE if mode == "drift_dominant" else params["term_sub_rate"]
    transcript_words = list(true_words)
    for pos in vocab_positions:
        if rng.random() < term_sub_rate:
            transcript_words[pos] = _near_miss(true_words[pos], rng)
    for i in range(n_words):
        if i not in vpos_set and rng.random() < GENERIC_SUB_RATE:
            transcript_words[i] = _near_miss(true_words[i], rng)

    # --- timing drift injection ---
    systematic_offset = np_rng.normal(0, params["offset_scale"])
    per_word_jitter = np_rng.normal(0, params["jitter_sd"], size=n_words)
    caption_timestamps = true_onsets + systematic_offset + per_word_jitter

    vad_noise = np_rng.normal(0, VAD_NOISE_SD, size=n_words)
    vad_onsets = true_onsets + vad_noise

    true_drift = float(np.median(np.abs(caption_timestamps - true_onsets)))

    n_term_errors = sum(
        1 for pos in vocab_positions if transcript_words[pos] != true_words[pos]
    )
    true_ter = n_term_errors / len(vocab_positions) if vocab_positions else 0.0

    needs_review_true = (true_drift > TAU_D) or (true_ter > TAU_T)

    return VideoRecord(
        video_id=video_id,
        caption_timestamps=caption_timestamps,
        vad_onsets=vad_onsets,
        vocab_positions=vocab_positions,
        transcript_words=transcript_words,
        true_words=true_words,
        true_drift=true_drift,
        true_ter=true_ter,
        needs_review_true=needs_review_true,
        regime=regime,
    )


def generate_main_corpus(n=300, seed=20260802):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    regimes = ["well"] * 157 + ["moderate"] * 92 + ["bad"] * 51
    rng.shuffle(regimes)
    return [generate_video(i, r, rng, np_rng, mode="main") for i, r in enumerate(regimes)]


def generate_drift_dominant_corpus(n_positive=150, n_negative=150, seed=20260802 + 1):
    """
    New drift-dominant stress-test subset: severe timing offsets injected while
    technical vocabulary remains accurate (generic-rate substitution only).
    Positives use the 'bad' drift regime; negatives use 'well' (near-perfect
    sync) so the corpus still contains true negatives to measure precision.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    videos = []
    for i in range(n_positive):
        videos.append(generate_video(i, "bad", rng, np_rng, mode="drift_dominant"))
    for i in range(n_negative):
        videos.append(generate_video(n_positive + i, "well", rng, np_rng, mode="drift_dominant"))
    rng.shuffle(videos)
    return videos
