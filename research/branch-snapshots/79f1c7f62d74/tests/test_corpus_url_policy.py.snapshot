from __future__ import annotations

import pytest

from scripts.corpus_url_policy import load_url_policy, validate_record_url


@pytest.fixture(scope="module")
def policy():
    return load_url_policy()[0]


def test_official_source_accepts_exact_domain_and_subdomain(policy):
    assert validate_record_url(
        "commonpile_libretexts_math",
        {"url": "https://math.libretexts.org/books/calculus"},
        policy,
    ) == (True, "accepted", "math.libretexts.org")


def test_lookalike_hostname_suffix_is_rejected(policy):
    ok, reason, _ = validate_record_url(
        "commonpile_libretexts_math",
        {"url": "https://math.libretexts.org.evil.example/book"},
        policy,
    )
    assert (ok, reason) == (False, "host_not_allowed")


def test_credentials_cannot_spoof_official_hostname(policy):
    ok, reason, _ = validate_record_url(
        "commonpile_libretexts_math",
        {"url": "https://libretexts.org@evil.example/book"},
        policy,
    )
    assert (ok, reason) == (False, "credentials_not_allowed")


def test_official_source_rejects_http_and_nonstandard_ports(policy):
    http = validate_record_url(
        "commonpile_usgpo_scitech",
        {"url": "http://www.govinfo.gov/document"},
        policy,
    )
    port = validate_record_url(
        "commonpile_usgpo_scitech",
        {"url": "https://www.govinfo.gov:8443/document"},
        policy,
    )
    assert (http[0], http[1]) == (False, "scheme_not_allowed")
    assert (port[0], port[1]) == (False, "nonstandard_port")


def test_web_crawl_source_accepts_http_but_rejects_reserved_hosts(policy):
    good = validate_record_url(
        "fineweb_en", {"url": "http://docs.python.org/tutorial"}, policy
    )
    bad = validate_record_url(
        "fineweb_en", {"url": "https://collector.invalid/document"}, policy
    )
    assert good == (True, "accepted", "docs.python.org")
    assert (bad[0], bad[1]) == (False, "reserved_hostname")


def test_missing_required_url_and_optional_abstract_url(policy):
    assert validate_record_url("commonpile_usgpo_scitech", {}, policy) == (
        False, "missing_url", None
    )
    assert validate_record_url("commonpile_arxiv_abstracts_scitech", {}, policy) == (
        True, "url_not_required", None
    )


def test_unknown_source_and_ip_literal_fail_closed(policy):
    unknown = validate_record_url("unregistered_source", {"url": "https://docs.python.org"}, policy)
    ip = validate_record_url("fineweb_en", {"url": "https://8.8.8.8/document"}, policy)
    assert unknown == (False, "unknown_source_policy", None)
    assert (ip[0], ip[1]) == (False, "ip_literal_not_allowed")


def test_metadata_url_is_supported_and_bad_policy_is_rejected(tmp_path):
    policy, _ = load_url_policy()
    assert validate_record_url(
        "commonpile_pubmed_scitech",
        {"metadata": {"url": "https://pubmed.ncbi.nlm.nih.gov/123"}},
        policy,
    ) == (True, "accepted", "pubmed.ncbi.nlm.nih.gov")

    bad = tmp_path / "bad-policy.json"
    bad.write_text('{"schema_version":"wrong","sources":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_url_policy(bad)
