from __future__ import annotations

import pytest

from scripts.corpus_url_policy import load_url_policy, validate_record_url


@pytest.fixture(scope="module")
def policy():
    return load_url_policy()[0]


def test_official_source_accepts_domain_and_subdomain(policy):
    assert validate_record_url("commonpile_libretexts_math", {"url":"https://math.libretexts.org/book"}, policy) == (True,"accepted","math.libretexts.org")


def test_lookalike_hostname_and_credentials_are_rejected(policy):
    lookalike=validate_record_url("commonpile_libretexts_math", {"url":"https://math.libretexts.org.attacker.com/book"}, policy)
    credentials=validate_record_url("commonpile_libretexts_math", {"url":"https://libretexts.org@evil.example/book"}, policy)
    assert lookalike[:2] == (False,"host_not_allowed")
    assert credentials[:2] == (False,"credentials_not_allowed")


def test_official_source_requires_https_and_standard_port(policy):
    assert validate_record_url("commonpile_usgpo_scitech", {"url":"http://www.govinfo.gov/doc"}, policy)[:2] == (False,"scheme_not_allowed")
    assert validate_record_url("commonpile_usgpo_scitech", {"url":"https://www.govinfo.gov:8443/doc"}, policy)[:2] == (False,"nonstandard_port")


def test_crawl_source_allows_http_but_rejects_reserved_hosts_and_ips(policy):
    assert validate_record_url("fineweb_en", {"url":"http://docs.python.org/tutorial"}, policy) == (True,"accepted","docs.python.org")
    assert validate_record_url("fineweb_en", {"url":"https://x.invalid/doc"}, policy)[:2] == (False,"reserved_hostname")
    assert validate_record_url("fineweb_en", {"url":"https://8.8.8.8/doc"}, policy)[:2] == (False,"ip_literal_not_allowed")


def test_missing_url_required_and_optional_sources(policy):
    assert validate_record_url("commonpile_usgpo_scitech", {}, policy) == (False,"missing_url",None)
    assert validate_record_url("commonpile_arxiv_abstracts_scitech", {}, policy) == (True,"url_not_required",None)
    assert validate_record_url("unknown_source", {"url":"https://docs.python.org"}, policy) == (False,"unknown_source_policy",None)


def test_metadata_url_extraction_and_policy_validation(tmp_path):
    policy,_=load_url_policy()
    assert validate_record_url("commonpile_pubmed_scitech", {"metadata":{"url":"https://pubmed.ncbi.nlm.nih.gov/123"}}, policy) == (True,"accepted","pubmed.ncbi.nlm.nih.gov")
    bad=tmp_path/"bad.json"
    bad.write_text('{"schema_version":"wrong","sources":{}}',encoding="utf-8")
    with pytest.raises(ValueError,match="schema_version"):
        load_url_policy(bad)
