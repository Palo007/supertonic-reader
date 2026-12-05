# -*- coding: utf-8 -*-
"""UI wiring for the tray window options in static/index.html.

Plain string asserts against the served HTML, same arrangement as
`tests/test_google_ui_wiring.py`. What these pin (plan todo 3, acceptance a-e):

- three `label.check` checkboxes with the agreed ids live inside #legacyHost -
  the one copy of every settings control;
- the id list that binds input+change to `saveSettings` carries all three (the
  list is null-UNSAFE: an id with no element takes the whole block down, so
  markup and list must ship together);
- `loadSettings` seeds each checkbox from its own settings key;
- `currentSettingsBody()` reads each `.checked`, so a normal save carries the
  current answers;
- the gear-tab index (`SET_GROUPS`) has one entry per key, and the hints say
  "desktop window" - in a browser or the Qt UI the switches do nothing, and
  the hint is where that is stated.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

TRAY = (("minimizeToTray", "minimize_to_tray"),
        ("closeToTray", "close_to_tray"),
        ("startToTray", "start_to_tray"))


def test_the_three_checkboxes_live_in_the_legacy_host():
    host = HTML.split('id="legacyHost"', 1)[1]
    for el, _ in TRAY:
        assert f'<label class="check" for="{el}"><input type="checkbox" id="{el}">' in host, el


def test_the_save_wiring_list_carries_all_three():
    start = HTML.index('["lang", "voice", "steps"')
    end = HTML.index("]", start)
    listed = HTML[start:end]
    for el, _ in TRAY:
        assert f'"{el}"' in listed, el


def test_loadsettings_seeds_each_from_its_key():
    for el, key in TRAY:
        assert f"st.{key} != null" in HTML, key
        assert f'$("{el}").checked = !!st.{key};' in HTML, key


def test_currentsettingsbody_reads_each_checked():
    for el, key in TRAY:
        assert f'{key}: $("{el}").checked,' in HTML, key


def test_the_index_has_one_row_per_key_that_says_desktop_window():
    start = HTML.index('{ id: "tray"')
    end = HTML.index("]},", start)
    group = HTML[start:end]
    for el, key in TRAY:
        assert f'el: "{el}", k: "{key}"' in group, key
    assert group.count("desktop window") == 3, "each hint states the scope"
