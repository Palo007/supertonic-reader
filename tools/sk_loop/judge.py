"""The ear: does a clip say a Slovak consonant hard or soft?

Whisper cannot answer that. It writes spelling, and its language model turns
`deti` and `ďeti` into the same word. This module uses a *phoneme* model
instead - facebook/wav2vec2-xlsr-53-espeak-cv-ft, exported once to int8 ONNX
(`tools/sk_loop/export_judge.py`) - whose output alphabet is espeak IPA and
holds both the hard (t d n l) and the soft (c ɟ ɲ ʎ) phones.

It never transcribes freely. For one position it builds the sentence's phone
string twice, hard and soft, identical everywhere else, and asks the CTC model
which of the two the audio supports better (forced choice). The margin is
logP(soft) - logP(hard) in nats: above zero the clip is soft, below zero hard.

CPU only, torch-free: onnxruntime + numpy, like `aligner.py`.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JUDGE_DIR = Path.home() / ".cache" / "supertonic3" / "sk_judge"
MODEL_FILE = "model_quantized.onnx"
RATE = 16000
THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "data" / "sk_judge_thresholds.json"


def thresholds() -> dict[str, float]:
    """The per-consonant soft/hard line that `calibrate.py` measured."""
    try:
        return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["thresholds"]
    except (OSError, ValueError, KeyError):
        return {}

# espeak's Slovak notation -> the phoneme model's notation. espeak writes the
# palatal stops Russian-style (tʲ dʲ); the model learned them as c ɟ.
HARD = {"t": "t", "d": "d", "n": "n", "l": "l",
        "tʲ": "t", "dʲ": "d", "ɲ": "n", "ʎ": "l", "c": "t", "ɟ": "d"}
SOFT = {"t": "c", "d": "ɟ", "n": "ɲ", "l": "ʎ",
        "tʲ": "c", "dʲ": "ɟ", "ɲ": "ɲ", "ʎ": "ʎ", "c": "c", "ɟ": "ɟ"}
# The model met Slovak-like soft stops under several labels (Czech c, Russian
# tʲ, Polish tɕ). A soft answer is the best of them; hard is the plain phone.
SOFT_ALTS = {"t": ("c", "tʲ", "tɕ"), "d": ("ɟ", "dʲ", "dʑ"),
             "n": ("ɲ", "nʲ"), "l": ("ʎ",)}
FRONT = {"e", "eː", "i", "iː", "ɛ", "ɪ"}
LETTER = {"t": "t", "d": "d", "n": "n", "l": "l"}


@dataclass
class Position:
    word: int          # index of the word in the sentence's espeak groups
    phone: int         # index of the consonant inside that word's phones
    base: str          # t d n l
    espeak_soft: bool  # what espeak itself would say


def _espeak():
    import slovak
    if slovak._get_backend() is None:
        raise RuntimeError("espeak-ng is not available")
    return slovak._get_backend()


WORD_RE = re.compile(r"[^\W\d_]+")


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def phones(text: str) -> list[list[str]]:
    """espeak phones for each word of the sentence, one group per word.

    Asked word by word (in one batched call), because a sentence-level answer
    glues clitics onto their neighbour ("na lúku" comes back as one group) and
    the groups then stop lining up with the words. A lone consonant word would
    come back as the letter's name ("vé"), so those are written directly.
    """
    from phonemizer.separator import Separator
    ws = words(text)
    ask = [w for w in ws if not (len(w) == 1 and w.lower() not in "aeiouy")]
    out = _espeak().phonemize(ask, separator=Separator(phone=" ", word="|")) if ask else []
    said = iter(out)
    groups = []
    for w in ws:
        if len(w) == 1 and w.lower() not in "aeiouy":
            groups.append([w.lower()])
        else:
            groups.append(next(said).replace("|", " ").split())
    return groups


VOWEL = FRONT | {"a", "aː", "o", "oː", "u", "uː", "æ", "ɔ"}


def positions(groups: list[list[str]], front_only: bool = True) -> list[Position]:
    """Every t/d/n/l (hard or soft) before a front vowel - or any vowel."""
    follow = FRONT if front_only else VOWEL
    found = []
    for wi, ph in enumerate(groups):
        for pi, p in enumerate(ph[:-1]):
            if p in HARD and ph[pi + 1] in follow:
                found.append(Position(wi, pi, HARD[p], p in ("tʲ", "dʲ", "ɲ", "ʎ", "c", "ɟ")))
    return found


class Judge:
    def __init__(self, model_dir: Path = JUDGE_DIR, threads: int | None = None):
        import onnxruntime as ort
        vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = vocab
        self.blank = vocab.get("<pad>", 0)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) // 2)
        self.sess = ort.InferenceSession(str(model_dir / MODEL_FILE), so,
                                         providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    # -- audio -> frame log-probs -------------------------------------------
    def logprobs(self, wav: np.ndarray, sr: int) -> np.ndarray:
        from aligner import _resample_mono
        x = _resample_mono(np.asarray(wav, dtype=np.float32), sr, RATE)
        x = (x - x.mean()) / (x.std() + 1e-7)
        with self._lock:
            logits = self.sess.run(None, {"input_values": x[None, :].astype(np.float32)})[0][0]
        m = logits.max(axis=-1, keepdims=True)
        return logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))

    # -- phones -> token ids -------------------------------------------------
    def ids(self, seq: list[str]) -> list[int]:
        out = []
        for p in seq:
            if p in self.vocab:
                out.append(self.vocab[p])
            elif p.rstrip("ː") in self.vocab:
                out.append(self.vocab[p.rstrip("ː")])
            else:                                   # split an unknown cluster
                for ch in p:
                    if ch in self.vocab:
                        out.append(self.vocab[ch])
        return out

    def ctc(self, logp: np.ndarray, ids: list[int]) -> float:
        """log P(ids | audio): the CTC forward algorithm over all paths."""
        T = logp.shape[0]
        ext = [self.blank]
        for i in ids:
            ext += [i, self.blank]
        S = len(ext)
        if S // 2 > T:
            return -np.inf
        ext = np.array(ext)
        skip = np.zeros(S, dtype=bool)          # may jump over a blank
        skip[2:] = (ext[2:] != self.blank) & (ext[2:] != ext[:-2])
        a = np.full(S, -np.inf)
        a[0] = logp[0, ext[0]]
        a[1] = logp[0, ext[1]]
        for t in range(1, T):
            prev1 = np.concatenate(([-np.inf], a[:-1]))
            prev2 = np.where(skip, np.concatenate(([-np.inf, -np.inf], a[:-2])), -np.inf)
            a = np.logaddexp(np.logaddexp(a, prev1), prev2) + logp[t, ext]
        return float(np.logaddexp(a[-1], a[-2]))

    # -- the question --------------------------------------------------------
    def margin(self, logp: np.ndarray, groups: list[list[str]], pos: Position,
               context: str = "espeak") -> float:
        """logP(soft) - logP(hard) at `pos`; every other phone kept as espeak said it."""
        def seq(target: str) -> list[str]:
            flat = []
            for wi, ph in enumerate(groups):
                for pi, p in enumerate(ph):
                    if wi == pos.word and pi == pos.phone:
                        flat.append(target)
                    elif p in HARD:
                        flat.append(SOFT[p] if p in ("tʲ", "dʲ", "ɲ", "ʎ") else p)
                    else:
                        flat.append(p)
            return flat
        soft = max(self.ctc(logp, self.ids(seq(alt))) for alt in SOFT_ALTS[pos.base])
        return soft - self.ctc(logp, self.ids(seq(pos.base)))

    def hear(self, wav: np.ndarray, sr: int, text: str,
             front_only: bool = True) -> list[tuple[Position, float]]:
        """Margin for every hard/soft-able position in the sentence."""
        groups = phones(text)
        lp = self.logprobs(wav, sr)
        return [(p, self.margin(lp, groups, p)) for p in positions(groups, front_only)]


def word_positions(text: str, target: str) -> tuple[list[list[str]], list[Position]]:
    """The positions that belong to `target` (first whole-word match) in `text`."""
    ws = words(text)
    groups = phones(text)
    idx = next((i for i, w in enumerate(ws) if w.lower() == target.lower()), None)
    if idx is None:
        return groups, []
    return groups, [p for p in positions(groups) if p.word == idx]
