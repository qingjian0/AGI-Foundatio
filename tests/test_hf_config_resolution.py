from __future__ import annotations

from scripts.export_hf_dataset import resolve_multilingual_configs


def test_multilingual_selector_excludes_exact_zh_yue_en_language_codes() -> None:
    names = [
        "cmn_Hani",
        "zho_Hans",
        "yue_Hant",
        "eng_Latn",
        "fra_Latn",
        "deu_Latn",
        "ben_Beng",
        "swh_Latn",
    ]
    assert resolve_multilingual_configs(names) == [
        "ben_Beng",
        "deu_Latn",
        "fra_Latn",
        "swh_Latn",
    ]


def test_multilingual_selector_does_not_drop_unrelated_codes_containing_substrings() -> None:
    names = ["beng_Beng", "yue_Hant", "eng_Latn", "cmn_Hani"]
    assert resolve_multilingual_configs(names) == ["beng_Beng"]


def test_multilingual_selector_is_deterministic_and_empty_when_no_other_languages() -> None:
    assert resolve_multilingual_configs(["eng_Latn", "cmn_Hani", "yue_Hant"]) == []
    assert resolve_multilingual_configs(["zho_Hans", "fra_Latn", "deu_Latn"]) == [
        "deu_Latn",
        "fra_Latn",
    ]
