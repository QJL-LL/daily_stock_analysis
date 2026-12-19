# 项目背景

本仓库通过 CLI、FastAPI、Agent 和 GitHub Actions 执行股票分析。主链路采集行情和资讯，构建技术面与消息面上下文，调用模型，生成报告并按已有配置保存和推送。具体协作规则见 `AGENTS.md`。

本次开发面向美股。现有验证场景是 `NVDA`、Yahoo Finance 行情、Tavily 新闻、SiliconFlow 的 `Qwen/Qwen3-8B` 和 `full` 报告。基准分支是 `main`。

V1.1 聚焦新闻证据。搜索结果的原标题、来源、可用发布日期、原文链接和相关性可在美股 Markdown 报告及配套 JSON 查阅。潜在影响采用带依据的条件判断。搜索服务返回的报道和字段均需读者独立核验。

V1.2.1 修复了 Agent 新闻复用、预取上下文、分歧说明、新闻相关性和搜索超时边界，基准提交为 `1ca395ce`。

V1.3 在既有 Yahoo/XNYS 免费行情链路上增加独立的美股日内高低价经验分布与 rolling walk-forward 回测。固定窗口为 60、120、252 个交易日；预测使用前收盘、因拆股调整后的 OHLC 和前一日可用 ATR14。结果写入 Markdown、`.forecast.json` 与 `.forecast_backtest.csv`。无足够样本、日线过期、疑似未调整公司行动或 ATR 不可用时不输出价格和概率。盘前条件模型在缺少对应历史时点快照时保持禁用。该模块不接收 LLM 生成的数字，不执行交易，也不增加推送渠道。

V1.3.1 在提交 `febc0a7d` 修复 Yahoo 已拆股调整 OHLCV 的重复复权风险，Linux CI 验证 HEAD 为 `784f7f42`。V1.4 以此为基准开发。

V1.4 模块 1 已建立独立的确定性交易辅助核心：复用已审计行情、技术指标和 V1.3.1 预测，按 60/120/252 日固定窗口输出短线、波段、长期条件计划。现有 `portfolio_context` 可提供 `avg_cost`/`cost_basis`、`quantity`、`available_cash`、`risk_budget`/`risk_budget_amount`、`risk_budget_pct`；不新增环境变量。新闻证据缺失、搜索不可用或存在尚未核验的近期直接新闻时，系统只允许 withheld/watch，不将新闻当作确定性方向依据。
