"""The app side of Gemini speech: settings, endpoints, part size, one lane."""
import json

from fastapi.testclient import TestClient

import app as app_module


def _settings(tmp_path, monkeypatch, **extra):
    p = tmp_path / "clipboard.json"
    p.write_text(json.dumps({"google_api_key": "k", **extra}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)


def test_bad_values_are_cleaned(tmp_path, monkeypatch):
    _settings(tmp_path, monkeypatch, gemini_tts_model="gpt-5", gemini_voices_seeded=True)
    s = app_module.read_settings()
    assert s["gemini_tts_model"] == "gemini-3.8-flash-lite-tts"
    assert s["gemini_tts_fallback"] is True


def test_old_file_hides_gemini_voices_once_and_keeps_the_ones_that_were_on(tmp_path, monkeypatch):
    # A file from before the Voices tab owned them: every Gemini voice is
    # hidden except the old "on" ones, and an own TTS key moves to the one key.
    _settings(tmp_path, monkeypatch, google_api_key="", gemini_tts_api_key="own",
              hidden_voices=["piper:x"], gemini_voices_enabled=["Kore"])
    s = app_module.read_settings()
    assert s["google_api_key"] == "own"
    assert "gemini_tts_api_key" not in s and "gemini_voices_enabled" not in s
    assert s["hidden_voices"][0] == "piper:x"
    assert "gemini:Puck" in s["hidden_voices"] and "gemini:Kore" not in s["hidden_voices"]
    assert len(s["hidden_voices"]) == 1 + 29


def test_a_save_after_the_seed_keeps_what_the_page_sent(tmp_path, monkeypatch):
    # The seed is in memory until a save; the page's own list must win.
    _settings(tmp_path, monkeypatch)
    c = TestClient(app_module.app)
    hv = c.get("/api/settings").json()["hidden_voices"]
    assert len(hv) == 30
    hv.remove("gemini:Kore")
    assert c.post("/api/settings", json={"hidden_voices": hv}).status_code == 200
    again = app_module.read_settings()
    assert "gemini:Kore" not in again["hidden_voices"] and len(again["hidden_voices"]) == 29
    assert json.loads(app_module.SETTINGS_PATH.read_text(encoding="utf-8"))["gemini_voices_seeded"] is True


def test_voice_endpoint_is_gone_and_config_lists_thirty(tmp_path, monkeypatch):
    _settings(tmp_path, monkeypatch)
    c = TestClient(app_module.app)
    assert c.get("/api/gemini-tts/voices").status_code == 404
    gem = [e for e in c.get("/api/config").json()["engines"] if e["id"] == "gemini"][0]
    assert len(gem["voices"]) == 30


def test_enabled_voice_gets_big_parts_and_one_lane(tmp_path, monkeypatch):
    _settings(tmp_path, monkeypatch)
    assert app_module._segment_chars_for("gemini:Kore") == 7000
    assert app_module._one_lane_for("gemini:Kore") is True
    assert app_module._segment_chars_for("F1") == 1500
    assert app_module._one_lane_for("F1") is False


def test_gemini_is_never_a_stand_in(tmp_path, monkeypatch):
    _settings(tmp_path, monkeypatch)
    pick = app_module._any_voice_for("sk")
    assert pick is None or not str(pick).startswith("gemini:")


def test_usage_endpoint(tmp_path, monkeypatch):
    from cloud_quota import DailyRequests
    _settings(tmp_path, monkeypatch)
    q = DailyRequests(tmp_path / "u.json", limit=10)
    monkeypatch.setattr(app_module, "_gemini_quota", q)
    # The endpoint asks the engine, which holds its own reference.
    monkeypatch.setattr(app_module._gemini_tts, "quota", q)
    body = TestClient(app_module.app).get("/api/gemini-tts/usage").json()
    assert body["limit"] == 10 and len(body["models"]) == 2 and body["keys"] == 1
    assert all(v == 0 for v in body["used"].values())


def test_extra_keys_are_cleaned_and_summed_in_usage(tmp_path, monkeypatch):
    from cloud_quota import DailyRequests
    _settings(tmp_path, monkeypatch,
              gemini_tts_extra_keys="k, k2;k2\n k3 " + ", x" * 20)
    s = app_module.read_settings()
    assert s["gemini_tts_extra_keys"][:2] == ["k2", "k3"]     # main key dropped
    assert len(s["gemini_tts_extra_keys"]) <= 10
    q = DailyRequests(tmp_path / "u.json", limit=10)
    monkeypatch.setattr(app_module._gemini_tts, "quota", q)
    body = TestClient(app_module.app).get("/api/gemini-tts/usage").json()
    assert body["keys"] == 4 and body["limit"] == 40           # k, k2, k3, x


def test_live_read_with_gemini_is_a_clear_409(tmp_path, monkeypatch):
    _settings(tmp_path, monkeypatch)
    r = TestClient(app_module.app, raise_server_exceptions=False).post(
        "/api/speak", json={"text": "Ahoj.", "voice": "gemini:Kore", "lang": "sk"})
    assert r.status_code == 409
    assert "long recordings only" in r.json()["detail"]
