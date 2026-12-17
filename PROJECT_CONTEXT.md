# 项目背景

本仓库通过 CLI、FastAPI、Agent 和 GitHub Actions 执行股票分析。主链路采集行情和资讯，构建技术面与消息面上下文，调用模型，生成报告并按已有配置保存和推送。具体协作规则见 `AGENTS.md`。

本次开发面向美股。现有验证场景是 `NVDA`、Yahoo Finance 行情、Tavily 新闻、SiliconFlow 的 `Qwen/Qwen3-8B` 和 `full` 报告。基准分支是 `main`。

V1.1 聚焦新闻证据。搜索结果的原标题、来源、可用发布日期、原文链接和相关性可在美股 Markdown 报告及配套 JSON 查阅。潜在影响采用带依据的条件判断。搜索服务返回的报道和字段均需读者独立核验。

V1.2.1 修复了 Agent 新闻复用、预取上下文、分歧说明、新闻相关性和搜索超时边界，基准提交为 `1ca395ce`。

V1.3 在既有 Yahoo/XNYS 免费行情链路上增加独立的美股日内高低价经验分布与 rolling walk-forward 回测。固定窗口为 60、120、252 个交易日；预测使用前收盘、因拆股调整后的 OHLC 和前一日可用 ATR14。结果写入 Markdown、`.forecast.json` 与 `.forecast_backtest.csv`。无足够样本、日线过期、疑似未调整公司行动或 ATR 不可用时不输出价格和概率。盘前条件模型在缺少对应历史时点快照时保持禁用。该模块不接收 LLM 生成的数字，不执行交易，也不增加推送渠道。
