from __future__ import annotations

import json
import pytest

from scripts.plan_hplt_acquisition import (
    build_hplt_plan,
    parse_hplt_map,
    select_hplt_shards,
)


def test_parse_hplt_map_sorts_highest_quality_first() -> None:
    language_map = "\n".join([
        "https://data.hplt-project.org/three/sorted/cmn_Hans/8_2.jsonl.zst",
        "https://data.hplt-project.org/three/sorted/cmn_Hans/10_1.jsonl.zst",
        "https://data.hplt-project.org/three/sorted/cmn_Hans/9_2.jsonl.zst",
        "https://data.hplt-project.org/three/sorted/cmn_Hans/9_1.jsonl.zst",
    ])
    shards = parse_hplt_map(language_map, "cmn_Hans")
    assert [(item["wds_bin"], item["part"]) for item in shards] == [
        (10, 1), (9, 1), (9, 2), (8, 2)
    ]


def test_parse_hplt_map_rejects_foreign_host_and_language_mismatch() -> None:
    with pytest.raises(ValueError, match="host or scheme"):
        parse_hplt_map(
            "https://example.com/three/sorted/cmn_Hans/10_1.jsonl.zst",
            "cmn_Hans",
        )
    with pytest.raises(ValueError, match="does not match language"):
        parse_hplt_map(
            "https://data.hplt-project.org/three/sorted/cmn_Hant/10_1.jsonl.zst",
            "cmn_Hans",
        )


def test_parse_hplt_map_rejects_duplicate_and_unknown_shard_names() -> None:
    url = "https://data.hplt-project.org/three/sorted/cmn_Hans/10_1.jsonl.zst"
    with pytest.raises(ValueError, match="duplicate shard"):
        parse_hplt_map(url + "\n" + url, "cmn_Hans")
    with pytest.raises(ValueError, match="unrecognized"):
        parse_hplt_map(
            "https://data.hplt-project.org/three/sorted/cmn_Hans/11_1.jsonl.zst",
            "cmn_Hans",
        )


def test_select_hplt_shards_uses_quality_interval_and_cap() -> None:
    urls = []
    for score, parts in ((10, 1), (9, 32), (8, 27), (7, 15), (6, 10), (5, 6)):
        urls.extend(
            f"https://data.hplt-project.org/three/sorted/cmn_Hans/{score}_{part}.jsonl.zst"
            for part in range(1, parts + 1)
        )
    shards = parse_hplt_map("\n".join(urls), "cmn_Hans")
    selected = select_hplt_shards(shards, min_wds=9, max_wds=10, max_shards=2)
    assert [(item["wds_bin"], item["part"]) for item in selected] == [(10, 1), (9, 1)]
    assert len(select_hplt_shards(shards, min_wds=9, max_wds=10)) == 33


def test_build_hplt_plan_records_rights_and_tokenizer_state() -> None:
    language_map = "\n".join([
        "https://data.hplt-project.org/three/sorted/cmn_Hans/10_1.jsonl.zst",
        "https://data.hplt-project.org/three/sorted/cmn_Hans/9_1.jsonl.zst",
    ])
    plan = build_hplt_plan(
        language_map, language="cmn_Hans",
        map_url="https://data.hplt-project.org/three/sorted/cmn_Hans.map",
        min_wds=10, max_wds=10, max_shards=1,
    )
    assert plan["available_shards"] == 2
    assert plan["selected_shards"] == 1
    assert plan["shards"][0]["wds_bin"] == 10
    assert plan["rights"]["license_review_status"] == "pending"
    assert plan["acquisition_status"] == "plan_only_not_downloaded"
    assert plan["token_count_status"].startswith("must_recount")
    assert json.loads(json.dumps(plan))["language"] == "cmn_Hans"


def test_select_hplt_shards_rejects_invalid_bounds_and_limits() -> None:
    with pytest.raises(ValueError, match="between 5 and 10"):
        select_hplt_shards([], min_wds=4, max_wds=10)
    with pytest.raises(ValueError, match="less than or equal"):
        select_hplt_shards([], min_wds=10, max_wds=9)
    with pytest.raises(ValueError, match="positive"):
        select_hplt_shards([], min_wds=10, max_wds=10, max_shards=0)
