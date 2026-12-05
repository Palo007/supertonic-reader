"""The words the user reported as wrong, with the hypothesis class(es) for each."""
GOLD: dict[str, tuple[str, ...]] = {
    "tunika": ("H1",), "tunike": ("H1",), "vtedy": ("H3",), "beštie": ("H2",),
    "teurg": ("H1", "H2", "H3"), "podíde": ("H5",), "odvtedy": ("H3",),
    "tunela": ("H1",), "paniky": ("H1",), "tunel": ("H1",), "panike": ("H1",),
    "kredencov": ("H1",), "diaľnicu": ("H2",), "nekropoly": ("H1",),
    "zvláštne": ("H4",), "audienciu": ("H1", "H2"),
}
CARRIERS = (
    "{W} je slovo, ktoré dnes čítam.",      # start (W capitalized)
    "Dnes čítam slovo {w} veľmi pomaly.",   # middle
    "Posledné slovo dnes je {w}.",          # end
)


def carrier_sentences(word: str) -> list[str]:
    return [c.format(W=word[:1].upper() + word[1:], w=word) for c in CARRIERS]
