import json
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

from src.services.news_report import append_news_report, build_news_report, save_news_sidecar


@dataclass
class Article:
    title: str = "NVDA earnings outlook"
    url: str = "https://publisher.example/article?utm_source=search"
    snippet: str = "Company guidance is discussed in the article."
    source: str = "publisher.example"
    published_date: str = "2026-12-08"
    published_date_raw: str = "2026-12-08T18:20:00-05:00"
    relevance_category: str = "direct_company_news"
    relevance_score: int = 92
    relevance_reasons: tuple = ("NVDA",)


def _response(*articles, success=True):
    return SimpleNamespace(provider="Tavily", results=articles, success=success)


def _build(*responses, available=True):
    return build_news_report(responses, search_available=available, title_key=str.casefold)


def test_report_uses_provider_fields_and_rule_based_impact(tmp_path):
    article = Article()
    evidence = _build(("latest_news", _response(article)))
    record = evidence["articles"][0]
    assert record["source_record"] == {
        "title": article.title,
        "source": article.source,
        "source_domain": article.source,
        "published_at": article.published_date_raw,
        "publication_status": "provider_reported",
        "url": article.url,
        "snippet": article.snippet,
        "provider": "Tavily",
        "dimension": "latest_news",
    }
    assert record["relevance"]["score"] == 92
    assert record["relevance"]["reasons"] == ("NVDA",)
    assert "财务表现" in record["headline_summary_zh"]
    assert record["potential_impact"]["basis"] == "earnings"
    assert record["ai_summary"] is None
    assert record["ai_inference"] is None
    result = SimpleNamespace(code="NVDA", query_id="offline", news_evidence=evidence,
                             news_summary="Fabricated article from model")
    markdown = append_news_report("# Dashboard", [result], "zh")
    for expected in (article.title, article.source, article.published_date_raw, article.url,
                     article.snippet, "尚待独立核验", "潜在影响及依据"):
        assert expected in markdown
    assert result.news_summary not in markdown
    report = tmp_path / "report.md"
    save_news_sidecar(report, [result])
    sidecar = report.with_suffix(".news.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["stocks"][0]["articles"][0]["source_record"] == record["source_record"]
    assert payload["stocks"][0]["verification_status"] == "not_independently_verified"


def test_cross_dimension_dedup_prefers_dated_copy_without_merging_distinct_editions():
    article = Article()
    missing = replace(article, url="https://www.publisher.example/article#top",
                      published_date=None, published_date_raw=None)
    syndicated = replace(article, url="https://other.example/story")
    edition = replace(article, url="https://other.example/todays-story",
                      published_date="2026-12-09", published_date_raw=None)
    evidence = _build(("latest_news", _response(missing)),
                      ("earnings", _response(article, syndicated, edition)))
    records = [entry["source_record"] for entry in evidence["articles"]]
    assert [item["url"] for item in records] == [article.url, edition.url]
    assert records[0]["dimension"] == "earnings"


def test_invalid_items_failed_responses_and_unknown_publication():
    article = Article()
    unrelated = replace(article, title="NVDA <script>alert(1)</script>", published_date="yesterday",
                        published_date_raw=None, source="", relevance_category=None)
    evidence = _build(
        ("risk_check", _response(article, success=False)),
        ("latest_news", _response(replace(article, url="javascript:alert(1)"),
                                  replace(article, url="https://[invalid"),
                                  replace(article, title=""), unrelated)),
    )
    entry, = evidence["articles"]
    assert entry["source_record"]["published_at"] is None
    assert entry["source_record"]["source"] == "publisher.example"
    assert entry["source_record"]["publication_status"] == "unknown"
    assert entry["potential_impact"] is None
    markdown = append_news_report("# Dashboard", [SimpleNamespace(code="NVDA", news_evidence=evidence)], "zh")
    assert "无法确认" in markdown
    assert "<script>" not in markdown
    assert "javascript:" not in markdown


def test_empty_unavailable_and_legacy_reports(tmp_path):
    for status, available in (("empty", True), ("search_unavailable", False)):
        evidence = _build(("latest_news", _response(success=False)), available=available)
        assert evidence["status"] == status
        assert evidence["articles"] == []
        result = SimpleNamespace(code="NVDA", query_id=None, news_evidence=evidence)
        markdown = append_news_report("# Dashboard", [result], "zh")
        assert "未获取到有效新闻" in markdown
        assert "没有负面新闻" not in markdown
    legacy = SimpleNamespace(code="NVDA")
    assert append_news_report("# Dashboard\n", [legacy], "en") == "# Dashboard\n"
    report = tmp_path / "legacy.md"
    save_news_sidecar(report, [legacy])
    assert not report.with_suffix(".news.json").exists()


def test_relative_tavily_date_is_not_published_as_an_absolute_provider_date():
    article = replace(Article(), published_date_raw="yesterday")
    evidence = _build(("latest_news", _response(article)))
    record = evidence["articles"][0]["source_record"]
    assert record["published_at"] is None
    assert record["publication_status"] == "unknown"


def test_tavily_result_preserves_original_time_after_normalization():
    from src.search_service import SearchService, TavilySearchProvider

    published = "Tue, 08 Dec 2026 18:20:00 -0500"
    payload = {
        "results": [
            None,
            {"title": None, "url": None},
            {
                "title": "NVDA earnings outlook",
                "url": "https://publisher.example/nvda",
                "publishedDate": published,
                "content": None,
            },
        ]
    }
    client = SimpleNamespace(search=lambda **kwargs: payload)
    with patch.dict("sys.modules", tavily=SimpleNamespace(TavilyClient=lambda **kwargs: client)):
        response = TavilySearchProvider([])._do_search("NVDA", "offline-test", max_results=4)

    assert response.success
    entry, = response.results
    assert entry.snippet == ""
    assert entry.source == "publisher.example"
    service = object.__new__(SearchService)
    normalized = service._normalize_and_limit_response(response, max_results=4, deduplicate=False)
    evidence = _build(("latest_news", normalized))
    assert evidence["articles"][0]["source_record"]["published_at"] == published
