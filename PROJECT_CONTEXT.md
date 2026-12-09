# 项目背景

本仓库通过 CLI、FastAPI、Agent 和 GitHub Actions 执行股票分析。主链路采集行情和资讯，构建技术面与消息面上下文，调用模型，生成报告并按已有配置保存和推送。具体协作规则见 `AGENTS.md`。

本次开发面向美股。现有验证场景是 `NVDA`、Yahoo Finance 行情、Tavily 新闻、SiliconFlow 的 `Qwen/Qwen3-8B` 和 `full` 报告。基准分支是 `main`。

V1.1 聚焦新闻证据。搜索结果的原标题、来源、可用发布日期、原文链接和相关性可在美股 Markdown 报告及配套 JSON 查阅。潜在影响采用带依据的条件判断。搜索服务返回的报道和字段均需读者独立核验。
