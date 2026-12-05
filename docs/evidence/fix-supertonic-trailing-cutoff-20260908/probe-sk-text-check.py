# -*- coding: utf-8 -*-
"""Verify task-6-live-qa.py SK fixtures match the plan's verbatim text."""
import importlib.util as u
import re

PATH = r"c:\Backup\Tools\TTS\.cline\evidence\fix-supertonic-trailing-cutoff-20260908\task-6-live-qa.py"
spec = u.spec_from_file_location("p", PATH)
m = u.module_from_spec(spec)
spec.loader.exec_module(m)

plan = open(
    r"c:\Backup\Tools\TTS\.cline\plans\fix-supertonic-trailing-cutoff-20260908.md",
    encoding="utf-8",
).read()
t = re.search(r"\x60(\u201e[^\x60]+)\x60 at 3\.0 for \x60supertonic:M1\x60",
              plan).group(1)
print("EQ_SK_FULL  =", m.SK_FULL == t)
print("EQ_SK_SEGMENTS =",
      m.SK_FULL == m.SK_FIRST + " Podrobnosti, kde k udalosti došlo, polícia neuviedla.")
print("SK_FIRST_ENDS =", m.SK_FIRST.endswith("zverejnila."))
print("plan_text_len =", len(t), "| sk_full_len =", len(m.SK_FULL))
if m.SK_FULL != t:
    for i, (a, b) in enumerate(zip(m.SK_FULL, t)):
        if a != b:
            print(f"first diff at {i}: probe {a!r} plan {b!r}")
            break