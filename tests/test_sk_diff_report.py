"""tools/sk_diff.report from tiny fixture JSONs: no model, no network."""
import json

from tools.sk_diff import report

WORDS = ["tunel", "podíde", "vtedy", "beštie"]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def pos(frac):
    return {"positions": [{"base": "n", "n": 30, "frac_soft": frac}]}


def fixture(tmp_path):
    ev = tmp_path / "evidence"
    dump(ev / "sk-diff-calibration.json", {
        "classes": {"SOFT": {"status": "trusted", "heldout": {"n": 40, "overall": 0.95, "ci95": [0.835, 0.986]}},
                    "LENGTH": {"status": "cannot-hear", "heldout": {"n": 80, "overall": 0.6, "ci95": [0.49, 0.7]}}},
        "false_alarms": {"n_words": 200, "voices": ["F1"], "takes": 2, "trusted_classes": ["SOFT"],
                         "per_class": {"SOFT": {"n_flagged": 1, "of": 200, "words_with_auto_site": 44,
                                                "flagged": [{"word": "žiadny", "site": "ni",
                                                             "heard_different_fraction": 0.75}]}}}})
    dump(ev / "sk-diff-baseline.json", {"words": {"tunel": {"sent_as": ["tuňel"], **pos(1.0)},
                                                   "podíde": {"sent_as": ["podíde"], **pos(1.0)}}})
    dump(ev / "sk-diff-baseline-after.json", {"words": {"tunel": {"sent_as": ["tunèl"], **pos(0.0)}}})
    dump(ev / "sk-diff-gold.json", {"words": {"tunel": {"verdict": "DETECTED"}, "podíde": {"verdict": "DETECTED"},
                                              "vtedy": {"verdict": "needs-ear"}, "beštie": {"verdict": "not-detected"}}})
    dump(ev / "sk-diff-apply.json", {"stuck": [{"word": "podíde", "status": "stuck"}],
                                     "needs_ear": [{"word": "vtedy", "spell": "vtedhy", "reason": "inserted h"}]})
    dump(ev / "sk-diff-fixsearch-soft.json", {"words": {"podíde": {"final": [
        {"label": "raw", "spell": "podíde", "stats": {"right_frac": 0.0}},
        {"label": "y", "spell": "podýde", "stats": {"right_frac": 0.07}}]}}})
    fixes = tmp_path / "fixes.json"
    dump(fixes, {"words": {"tunel": {"from": "tuňel", "say": "tunèl", "lemma": "tunel", "lever": "è",
                                     "before": 0.0, "after": 1.0},
                           "tunela": {"from": "tuňela", "say": "tunèla", "lemma": "tunel", "lever": "è"}}})
    return ev, fixes


def test_report_has_status_counts_and_every_section(tmp_path):
    ev, fixes = fixture(tmp_path)
    out = tmp_path / "out" / "r.html"
    r = report.build(ev, fixes, out, words=WORDS)
    assert r["model"]["counts"] == {"fixed": 1, "held for ear": 1, "stuck": 1, "cannot hear": 1,
                                    "not fixed": 0, "not measured": 0}
    page = out.read_text(encoding="utf-8")
    for needle in ("Calibration per class", "The reported words", "Counts per status", "Shipped rows by lemma",
                   "False alarms", "prefers-color-scheme: dark", "<b>1</b>fixed", "<b>2</b>rows shipped",
                   "tunèl", "podýde (y) 7%", "vtedhy", "žiadny", "tuňel"):
        assert needle in page, needle
    assert "http://" not in page and "https://" not in page and "<script" not in page


def test_missing_files_give_not_measured_not_a_crash(tmp_path):
    out = tmp_path / "r.html"
    r = report.build(tmp_path / "nothing", tmp_path / "no-fixes.json", out, words=WORDS)
    page = out.read_text(encoding="utf-8")
    assert page.count("not measured") >= 5
    assert r["model"]["counts"]["not measured"] == len(WORDS)
    assert "sk-diff-calibration.json" in page          # named as not found
    assert r["model"]["detected"] is None


def test_partial_data_still_builds(tmp_path):
    ev, fixes = fixture(tmp_path)
    (ev / "sk-diff-baseline-after.json").unlink()
    (ev / "sk-diff-calibration.json").unlink()
    r = report.build(ev, fixes, tmp_path / "p.html", words=WORDS)
    page = (tmp_path / "p.html").read_text(encoding="utf-8")
    assert "False alarms" in page and r["model"]["counts"]["fixed"] == 1


def test_docx_only_when_python_docx_is_importable(tmp_path):
    ev, fixes = fixture(tmp_path)
    r = report.build(ev, fixes, tmp_path / "d.html", words=WORDS)
    try:
        import docx  # noqa: F401
        have = True
    except ImportError:
        have = False
    assert r["docx"] is have and (tmp_path / "d.docx").exists() is have
