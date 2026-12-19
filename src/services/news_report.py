"""Build public news evidence from search records, independently of LLM output."""

import json
import re
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

from src.services.news_quality import WINDOWS, classify_source, evidence_id, publication_window, same_event
from src.services.us_market_data import market_report_lines
from src.services.us_intraday_forecast import forecast_report_lines
from src.services.us_trade_assistant import trade_report_lines


# A match describes what the headline mentions. It never asserts an event occurred.
_TOPICS = (
    (r"\b(?:earnings|revenue|profit|guidance)\b|财报|营收|利润|业绩", "财务表现或业绩指引",
     "若原文确认实际业绩或指引偏离预期，可能影响估值预期。",
     "Confirmed results or guidance that diverge from expectations may affect valuation.",
     "확인된 실적이나 가이던스가 예상과 다르면 가치 평가에 영향을 줄 수 있습니다."),
    (r"\b(?:export controls?|export restrictions?|antitrust|sanctions?|regulat\w*)\b|出口管制|反垄断|制裁|监管",
     "监管或贸易限制", "若原文确认措施适用范围涉及目标公司，可能影响合规成本或销售。",
     "Measures confirmed to apply to the company may affect compliance costs or sales.",
     "회사에 적용되는 조치가 확인되면 규제 준수 비용이나 매출에 영향을 줄 수 있습니다."),
    (r"\b(?:orders?|contracts?|partnerships?|supply agreements?)\b|合同|订单|合作协议", "订单或商业合作",
     "若原文证实已签署重大订单或协议，其金额和执行条件可能影响未来收入预期。",
     "A significant signed agreement may affect revenue expectations depending on its terms.",
     "중요한 계약이 체결되었다면 계약 조건에 따라 매출 전망에 영향을 줄 수 있습니다."),
)


def _article_url(raw):
    if not isinstance(raw, str) or re.search(r"[\s<>\\\x00-\x1f]", raw):
        return None
    try:
        url = urlsplit(raw)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            return None
        port = url.port
    except ValueError:
        return None
    host = url.hostname.removeprefix("www.")
    if port and (url.scheme, port) not in {("http", 80), ("https", 443)}:
        host += f":{port}"
    query = sorted((k, v) for k, v in parse_qsl(url.query, keep_blank_values=True)
                   if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"})
    return (host, url.path.rstrip("/"), urlencode(query)), url.hostname


def _publication_date(value):
    if not isinstance(value, str):
        return None
    try:
        # Keep the provider's precision and offset instead of inventing a time.
        return date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).date()
    except ValueError:
        try:
            return parsedate_to_datetime(value).date()
        except ValueError:
            return None


def build_news_report(responses, *, search_available, title_key, as_of=None):
    """Keep report-eligible articles, preferring dated copies across dimensions."""
    as_of = as_of or datetime.now(timezone.utc)
    candidates = []
    for dimension, response in responses:
        if not response or not response.success:
            continue
        for item in response.results:
            parsed_url = _article_url(item.url)
            if not parsed_url or not isinstance(item.title, str) or not item.title.strip():
                continue
            key, domain = parsed_url
            date_value = getattr(item, "published_date_raw", None) or item.published_date
            published = _publication_date(date_value)
            window = publication_window(date_value, item.title, as_of, context=item.snippet or "")
            provenance = classify_source(domain, item.url, item.title)
            article = {
                "evidence_id": evidence_id(key),
                "window": window,
                "provenance": provenance,
                "eligible_for_latest_news": (
                    window in WINDOWS[:3]
                    and provenance["type"] in {"regulatory_filing", "established_media"}
                    and provenance["claim_type"] != "unverified_allegation"
                    and item.relevance_category == "direct_company_news"
                ),
                "related_sources": [],
                "source_record": {
                    "title": item.title,
                    "source": item.source or domain,
                    "source_domain": domain,
                    "published_at": date_value if published else None,
                    "publication_status": "provider_reported" if published else "unknown",
                    "url": item.url,
                    "snippet": item.snippet,
                    "provider": response.provider,
                    "dimension": dimension,
                },
                "relevance": {
                    "category": item.relevance_category,
                    "score": item.relevance_score,
                    "reasons": item.relevance_reasons or [],
                },
                "ai_summary": None,
                "ai_inference": None,
            }
            match = next(((m, topic) for topic in _TOPICS if (m := re.search(topic[0], item.title, re.I))), None)
            if match:
                term, (_, zh, impact_zh, impact_en, impact_ko) = match
                article["headline_summary_zh"] = f"原标题提及{zh}（{term.group()}）。"
                article["potential_impact"] = {
                    "zh": impact_zh, "en": impact_en, "ko": impact_ko,
                    "basis": term.group(),
                }
            else:
                article["headline_summary_zh"] = (
                    item.title if re.search(r"[\u4e00-\u9fff]", item.title) else None
                )
                article["potential_impact"] = None
            candidates.append((key, title_key(item.title), published, article))

    by_url = set()
    exact_editions = {}
    articles = []
    for url_key, headline, published, article in sorted(candidates, key=lambda row: (
        not row[3]["eligible_for_latest_news"], row[2] is None,
        row[3]["provenance"]["credibility"] not in {"high", "medium"},
    )):
        if url_key in by_url:
            continue
        by_url.add(url_key)
        exact_key = (headline, published)
        match = exact_editions.get(exact_key)
        if match is None and published is not None:
            match = next((entry for entry in articles if same_event(entry, article)), None)
        if match is not None:
            match["related_sources"].append(article)
            exact_editions[exact_key] = match
            continue
        exact_editions[exact_key] = article
        articles.append(article)
    articles.sort(key=lambda row: WINDOWS.index(row["window"]))
    return {
        "status": "available" if articles else ("empty" if search_available else "search_unavailable"),
        "verification_status": "not_independently_verified",
        "as_of": as_of.isoformat(),
        "latest_news_event_count": sum(row["eligible_for_latest_news"] for row in articles),
        "articles": articles,
    }


def _plain(value):
    return re.sub(r"([\\`*_{}\[\]()#!|~])", r"\\\1", escape(" ".join(str(value).split()), quote=False))


def append_news_report(markdown, results, language):
    """Append one shared section to the existing notification Markdown."""
    def label(zh, en, ko):
        return {"en": en, "ko": ko}.get(language, zh)

    sections = []
    for result in results:
        evidence = getattr(result, "news_evidence", None)
        if evidence is None:
            continue
        heading = label("新闻证据", "News evidence", "뉴스 근거")
        lines = [f"## {heading} · {_plain(result.code)}", ""]
        if not evidence["articles"]:
            lines.append(label("未获取到有效新闻。", "No usable news was retrieved.", "사용할 수 있는 뉴스를 확보하지 못했습니다."))
            if evidence["status"] == "search_unavailable":
                lines.append(label("搜索渠道不可用。", "News search was unavailable.", "뉴스 검색을 사용할 수 없었습니다."))
        else:
            lines.append(label("以下原始字段来自搜索服务，尚待独立核验。影响为规则推断。",
                               "Original fields are search-provider records pending independent verification. Impact is rule-based.",
                               "원본 필드는 검색 서비스에서 제공되었으며 독립적인 확인이 필요합니다. 영향은 규칙 기반 추론입니다."))
            lines.append(f"{label('纳入最新新闻评分的事件', 'Eligible recent events', '최근 평가 대상 사건')} · "
                         f"{evidence.get('latest_news_event_count', 0)}")
        quality = evidence.get("market_data_quality")
        if quality:
            quote_status = {
                "realtime": label("实时", "Realtime", "실시간"),
                "delayed": label("延迟", "Delayed", "지연"),
                "fallback": label("回退行情", "Fallback", "대체 시세"),
                "unverified": label("实时性未核实", "Freshness unverified", "실시간 여부 미확인"),
                "unavailable": label("行情缺失", "Quote unavailable", "시세 없음"),
            }.get(quality["status"], quality["status"])
            lines.append(f"- {label('行情质量', 'Quote quality', '시세 품질')} · {quote_status}")
            if quality.get("trade_levels_status") == "withheld":
                lines.append(f"- {label('已停用具体交易点位', 'Trade levels withheld', '거래 가격 수준 비공개')}")
            next_check = quality.get("next_check_time") or label("日历未能确认", "Calendar unverified", "거래일 미확인")
            lines.append(f"- {label('下次检查（纽约时间）', 'Next check (New York)', '다음 확인 (뉴욕 시간)')} · {_plain(next_check)}")
        claims = evidence.get("analysis_claims") or []
        count = evidence.get("unverified_claim_count", 0)
        if count:
            lines.append(f"- {label('未核实且已省略的 AI 判断', 'Unverified AI claims omitted', '미확인 AI 주장 생략')} · {count}")
        if claims:
            lines.append(f"\n**{label('AI 综合判断与引用', 'AI analysis and citations', 'AI 분석 및 인용')}**")
            for claim in claims:
                status = (label("引用已匹配 · AI 推断待核实", "Citation matched · AI inference unverified", "인용 일치 · AI 추론 미확인")
                          if claim["status"] == "cited_ai_inference"
                          else label("未核实", "Unverified", "미확인"))
                lines.append(f"- {status} · {_plain(claim['text'])}")
        unknown = label("无法确认", "Unknown", "확인 불가")
        current_window = None
        for article in evidence["articles"]:
            record = article["source_record"]
            window = article.get("window", "unknown")
            if window != current_window:
                bucket = {
                    "24h": label("最近 24 小时", "Last 24 hours", "최근 24시간"),
                    "72h": label("72 小时窗", "72-hour window", "72시간 범위"),
                    "7d": label("7 天窗", "Seven-day window", "7일 범위"),
                    "historical": label("历史背景", "Historical background", "과거 배경"),
                    "unknown": label("发布时间未知", "Unknown publication date", "게시 시간 미확인"),
                }[window]
                lines.extend(("", f"### {bucket}"))
                current_window = window
            url = quote(record["url"], safe=":/?#[]@!$&'*+,;=%")
            lines.extend(("", f"#### {_plain(record['title'])} · {_plain(article.get('evidence_id', ''))}"))
            lines.append(f"- {label('媒体来源', 'Source', '출처')} · {_plain(record['source'])}")
            provenance = article.get("provenance") or {}
            if provenance:
                lines.append(f"- {label('来源类型 / 可信度 / 主张类别', 'Source type / credibility / claim type', '출처 유형 / 신뢰도 / 주장 유형')} · "
                             + " / ".join(_plain(provenance[key]) for key in ("type", "credibility", "claim_type")))
            lines.append(f"- {label('发布时间', 'Publication time', '게시 시간')} · {_plain(record['published_at'] or unknown)}")
            lines.append(f"- [{label('原文', 'Original article', '원문')}]({url})")
            if language == "zh":
                translation = article.get("ai_summary")
                if translation:
                    lines.append(f"- AI 中文标题（待核验） · {_plain(translation['title_zh'])}")
                    lines.append(f"- AI 中文摘要（待核验） · {_plain(translation['summary_zh'])}")
                else:
                    lines.append(f"- 中文标题概述 · {_plain(article['headline_summary_zh'] or '暂无可核对的中文概述')}")
            for mirror in article.get("related_sources") or []:
                other = mirror["source_record"]
                if other["source_domain"].removeprefix("www.") == record["source_domain"].removeprefix("www."):
                    continue
                mirror_url = quote(other["url"], safe=":/?#[]@!$&'*+,;=%")
                lines.append(f"- {label('交叉核验线索', 'Cross-check lead', '교차 확인 링크')} · "
                             f"[{_plain(other['source'])}]({mirror_url}) · {mirror['evidence_id']}")
            if record["snippet"]:
                lines.append(f"- {label('搜索摘录', 'Search excerpt', '검색 발췌')} · {_plain(record['snippet'])}")
            relevance = article["relevance"]
            category = relevance["category"] or unknown
            reasons = " / ".join(relevance["reasons"]) if language == "zh" else ""
            relevance_text = " · ".join(str(value) for value in (category, relevance["score"], reasons)
                                       if value is not None and value != "")
            lines.append(f"- {label('标的相关性', 'Stock relevance', '종목 관련성')} · {_plain(relevance_text)}")
            impact = article["potential_impact"]
            if impact:
                impact_text = f"{impact.get(language, impact['zh'])} ({impact['basis']})"
            else:
                impact_text = label("原始字段不足以判断影响。", "Insufficient source detail to assess impact.",
                                    "영향을 판단하기에 원본 정보가 부족합니다.")
            lines.append(f"- {label('潜在影响及依据', 'Potential impact and basis', '잠재 영향과 근거')} · {_plain(impact_text)}")
        lines.extend(market_report_lines(getattr(result, "us_market_data", None), language))
        lines.extend(forecast_report_lines(getattr(result, "us_price_forecast", None), language))
        lines.extend(trade_report_lines(getattr(result, "us_trade_analysis", None), language))
        sections.append("\n".join(lines))
    return "\n\n".join([markdown.rstrip(), *sections]) if sections else markdown


def save_news_sidecar(markdown_path, results):
    stocks = [{"code": result.code, "query_id": result.query_id, **result.news_evidence}
              for result in results if getattr(result, "news_evidence", None) is not None]
    if not stocks:
        return
    path = Path(markdown_path).with_suffix(".news.json")
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            json.dump({"schema_version": 1, "stocks": stocks}, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
