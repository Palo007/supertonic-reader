"""A saved long recording keeps its accented name (bug: "Sú všetky" -> "S_ v_etky")."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app as app_module
from app import download_name


def test_slovak_letters_survive():
    assert download_name("Sú všetky hodnotenia násilné") == "Sú všetky hodnotenia násilné"


def test_windows_forbidden_characters_become_underscores():
    assert download_name('a<b>c:d"e/f\\g|h?i*j') == "a_b_c_d_e_f_g_h_i_j"
    assert download_name("tab\there") == "tab_here"


def test_empty_and_dot_names_fall_back():
    assert download_name("") == "audiobook"
    assert download_name("  ...  ") == "audiobook"


def test_download_header_carries_the_utf8_name(tmp_path, monkeypatch):
    mp3 = tmp_path / "out.mp3"
    mp3.write_bytes(b"ID3")
    job = SimpleNamespace(name="Sú všetky hodnotenia násilné", output=mp3)
    monkeypatch.setattr(app_module, "jobs", lambda: SimpleNamespace(get=lambda _id: job))
    r = TestClient(app_module.app).get("/api/jobs/x/download")
    assert r.status_code == 200
    cd = r.headers["content-disposition"]
    assert "filename*=utf-8''S%C3%BA%20v%C5%A1etky%20hodnotenia%20n%C3%A1siln%C3%A9.mp3" in cd
