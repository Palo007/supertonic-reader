import json
import numpy as np

from tools.sk_diff import cache, gold


class FakeSyn:
    def __init__(self):
        self.wav = np.linspace(-1, 1, 1600, dtype=np.float32)
        self.sample_rate = 44100


class FakeEngine:
    def __init__(self, ok=True, boom=False):
        self.calls = 0
        self.ok, self.boom = ok, boom

    def validate_text(self, t):
        return (self.ok, [] if self.ok else ["x"])

    def synthesize(self, text, voice, lang, **kw):
        self.calls += 1
        if self.boom:
            raise RuntimeError("boom")
        return FakeSyn()


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def logprobs(self, wav, sr):
        self.calls += 1
        return np.zeros((5, 7), dtype=np.float32)


def test_render_hit(tmp_path):
    e = FakeEngine()
    a = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)
    b = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)
    assert e.calls == 1 and a[1] == b[1] == 44100 and a[0].shape == b[0].shape


def test_render_stores_lossless_flac_and_first_call_equals_replay(tmp_path):
    e = FakeEngine()
    a = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)
    key = cache.key_of("st", "F1", "sk", "ahoj", 0, None)
    assert cache.clip_path(key, tmp_path) == tmp_path / "wav" / f"{key}.flac"
    assert not (tmp_path / "wav" / f"{key}.wav").exists()
    b = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)
    assert a[1] == 44100 and np.array_equal(a[0], b[0])   # same input to the listeners on first call and replay


def test_render_at_the_listener_rate_when_set(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "STORE_RATE", cache.CLIP_RATE)
    a = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=FakeEngine(), cache_dir=tmp_path)
    assert a[1] == cache.CLIP_RATE


def test_render_full_keeps_a_wav(tmp_path):
    e = FakeEngine()
    a = cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path, full=True)
    key = cache.key_of("st", "F1", "sk", "ahoj", 0, None)
    assert a[1] == 44100 and cache.clip_path(key, tmp_path).suffix == ".wav"
    assert cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)[1] == 44100
    assert e.calls == 1


def _sine(n=44100):
    t = np.arange(n, dtype=np.float32) / 44100
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_convert_to_flac_is_lossless_and_keeps_the_keep_list(tmp_path):
    import soundfile as sf
    d = tmp_path / "wav"
    d.mkdir()
    sf.write(d / "aaa.wav", _sine(), 44100, subtype="PCM_16")
    sf.write(d / "fff.wav", _sine(), 44100, subtype="FLOAT")
    sf.write(d / "bbb.wav", _sine(), 44100, subtype="PCM_16")
    before = sf.read(d / "aaa.wav", dtype="float32")[0]
    res = cache.convert_to_flac(cache_dir=tmp_path, keep={"bbb"}, workers=1)
    assert res["converted"] == 2 and res["failed"] == 0 and res["kept_full"] == 1
    assert not (d / "aaa.wav").exists() and (d / "bbb.wav").exists()
    after, sr = sf.read(d / "aaa.flac", dtype="float32")
    assert sr == 44100 and np.array_equal(before, after)                 # a 16-bit clip is copied exactly
    assert sf.info(str(d / "fff.flac")).subtype == "PCM_24"              # a float clip keeps 24 bits
    assert cache.clip_path("aaa", tmp_path).suffix == ".flac" and cache.clip_path("bbb", tmp_path).suffix == ".wav"
    assert cache.convert_to_flac(cache_dir=tmp_path, keep={"bbb"}, dry=True)["to_convert"] == 0


def test_convert_to_flac_at_16k_when_asked(tmp_path):
    import soundfile as sf
    d = tmp_path / "wav"
    d.mkdir()
    sf.write(d / "aaa.wav", _sine(), 44100, subtype="PCM_16")
    assert cache.convert_to_flac(cache_dir=tmp_path, keep=set(), workers=1, rate=16000)["converted"] == 1
    w, sr = sf.read(d / "aaa.flac")
    assert sr == 16000 and abs(len(w) - 16000) <= 2


def test_keep_full_keys_reads_canary_and_listening_pages(tmp_path):
    canary = tmp_path / "canary.json"
    canary.write_text(json.dumps({"items": [{"key": "c1"}, {"key": "c2"}]}), encoding="utf-8")
    (tmp_path / "ear9").mkdir()
    (tmp_path / "ear9" / "key.json").write_text(json.dumps(
        {"01": {"word": "x", "A": {"text": "Veta jedna."}, "B": {"text": "Veta dva."}}}), encoding="utf-8")
    keys = cache.keep_full_keys(tmp_path, canary)
    want = {cache.key_of("supertonic", "F1", "sk", s, 0, None) for s in ("Veta jedna.", "Veta dva.")}
    assert keys == {"c1", "c2"} | want


def test_take_changes_key(tmp_path):
    assert cache.key_of("s", "F1", "sk", "a", 0, None) != cache.key_of("s", "F1", "sk", "a", 1, None)
    e = FakeEngine()
    cache.render("st", "F1", "sk", "ahoj", 0, None, engine=e, cache_dir=tmp_path)
    cache.render("st", "F1", "sk", "ahoj", 1, None, engine=e, cache_dir=tmp_path)
    assert e.calls == 2


def test_failure_cached(tmp_path):
    e = FakeEngine(boom=True)
    assert cache.render("st", "F1", "sk", "x", 0, None, engine=e, cache_dir=tmp_path) is None
    assert cache.render("st", "F1", "sk", "x", 0, None, engine=e, cache_dir=tmp_path) is None
    assert e.calls == 1
    e2 = FakeEngine(ok=False)
    assert cache.render("st", "F1", "sk", "y", 0, None, engine=e2, cache_dir=tmp_path) is None
    assert e2.calls == 0


def test_logits_hit(tmp_path):
    j = FakeJudge()
    w = np.zeros(100, dtype=np.float32)
    a = cache.logits(j, "k", w, 16000, cache_dir=tmp_path)
    b = cache.logits(j, "k", w, 16000, cache_dir=tmp_path)
    assert j.calls == 1 and a.shape == b.shape == (5, 7)


def test_gold_and_carriers():
    assert len(gold.GOLD) == 16
    s = gold.carrier_sentences("tunel")
    assert s[0].startswith("Tunel ") and "slovo tunel veľmi" in s[1] and s[2].endswith("tunel.")


def test_raw_condition_is_untouched():
    sent = "Dnes čítam slovo tunel veľmi pomaly."
    assert cache.raw_text(sent) == sent
    assert set(cache.CONDITIONS) == {"live", "raw", "dict"}
    assert cache.CONDITIONS["raw"] is cache.raw_text


def test_engine_namespace_stamps_the_existing_cache_then_namespaces_a_changed_engine(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"engine one")
    doc = tmp_path / "engine.json"
    assert cache.engine_namespace([f], doc) == ""                      # first run: stamp, keys unchanged
    assert json.loads(doc.read_text(encoding="utf-8"))["sha"] == cache.engine_sha([f], doc)
    assert cache.engine_namespace([f], doc) == ""
    f.write_bytes(b"engine two, longer")                               # a model update
    ns = cache.engine_namespace([f], doc)
    assert ns and ns == cache.engine_sha([f], doc)
    assert json.loads(doc.read_text(encoding="utf-8"))["sha"] != ns    # the stamp keeps naming the old engine
    assert cache.engine_namespace([], doc) == ""                       # no model files found: no namespace


def test_key_of_prefixes_the_namespace_only_for_supertonic(monkeypatch):
    base = cache.key_of("s", "F1", "sk", "a", 0, None)
    monkeypatch.setattr(cache, "_ns_memo", {"ns": "abc123"})
    assert cache.key_of("s", "F1", "sk", "a", 0, None) == base
    k = cache.key_of("supertonic", "F1", "sk", "a", 0, None)
    assert k.startswith("abc123-") and len(k) == 7 + 40


def test_convert_leaves_an_empty_clip_and_survives_a_broken_one(tmp_path):
    import soundfile as sf
    d = tmp_path / "wav"
    d.mkdir()
    sf.write(d / "empty.wav", np.zeros(0, dtype=np.float32), 44100, subtype="PCM_16")
    (d / "broken.wav").write_bytes(b"RIFF not really")
    sf.write(d / "good.wav", _sine(), 44100, subtype="PCM_16")
    res = cache.convert_to_flac(cache_dir=tmp_path, keep=set(), workers=2)
    assert res["converted"] == 1 and res["empty_left_as_wav"] == 1 and res["failed"] == 1
    assert (d / "empty.wav").exists() and (d / "good.flac").exists() and not list(d.glob("*.tmp"))
