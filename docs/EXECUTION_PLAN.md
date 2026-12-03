# OKX Quant Agent Harness — 分阶段具体执行计划

本文档面向 **双目标（求职作品集 + 长期自用量化框架）**，把全项目拆分为 3 个可独立验收的里程碑。每一阶段都对应可运行的代码、可验证的测试门槛和可写进简历的实测产出。

---

## v0.1 代码契约已固化的 3 条核心机制（Week 1 已完成）

在写第一行业务回测前，以下 3 条架构契约已在 `src/okxquant/` 中通过强类型与自动化测试固化：

1. **原生 `Strategy` 协议 + 带 AlphaAgent 复杂度上限的 `strategy/1` DSL 编译器**
   - 引擎面向统一的确定性协议 `Strategy.on_bar(ctx) -> TargetAllocation | None`（支持 `1m/5m/15m/1h/4h`），AI 编译出的 `CompiledDslStrategy` 与手写 Python/ML 策略实现同一接口，确保长期自用不被 JSON DSL 锁死。
   - 编译器强制执行白名单算子、静态类型检查、严格禁止 `lag <= 0` 前视、`ComplexityLimits`（最大深度/节点数/数值参数数）和交换律规范化哈希去重；并补齐了 `cooldown_bars`、`stop_loss_bps`、`trailing_stop_bps` 与 `ExecutionPolicy`（限价偏移、TTL、再平衡死区）。
2. **MCP 兼容的服务端受控工具协议 + SQLite 崩溃恢复 + 封存集硬锁**
   - `ToolRegistry` 集中定义所有工具的 Pydantic 契约（`extra="forbid"`），同一份服务端约束直接通过 `export_mcp_tools()` 导出标准 MCP Schema。
   - `SQLiteHarnessStore` 实现 `(mission_id, action_id)` 幂等恢复、预算硬截断，以及跨任务防偷看的 `sealed_holdout_locks`（禁止换任务名反复查询同一封存测试区间）。
3. **FinRelBench 三层可靠性评测契约 + Decimal 精确账本与不变量自检**
   - `ReliabilityScorecard` 从“可执行率 / 边界与归因忠实度 / 样本外提名状态”三层衡量 Agent（Reliable Before Profitable）。
   - `Ledger` 禁用二进制浮点，实现按币种冻结/解冻、基础币与计价币分开扣费、跨渠道 `(env, inst_id, ord_id, trade_id)` 成交幂等与 `check_invariants()` 离线异常检出。

---

## Milestone 1（v0.1，第 1–5 周）：离线研究闭环 + 首版求职可投作品集

> **阶段目标**：彻底打通“历史数据 → 确定性回测 → 真实 LLM 自主研究 → 独立封存终评 → 对照实验数据表”，产出第一个能直接写进简历的完整仓库版本。

| 周次 | PR / 交付模块 | 具体工程任务 | 验收门槛（必须自动化通过） |
|---|---|---|---|
| **W1（已完成）** | `v0.1-contracts` | `pyproject.toml`/`uv` 骨架、`domain/`、`ledger/`、`strategy/`、`spec/`、`compiler/`、`harness/`、`storage/`、`cli/` | `pytest`、`ruff`、`mypy --strict` 全绿；第 11 节 USDT/BTC 扣费手算一致；非法 DSL 与封存越权全部拦截 |
| **W2（已完成）** | `market-data` + `backtest-engine` | 1. OKX REST `history-candles` 分页采集（`1m/15m/1h`）、缺口/冲突检查、Parquet 原子写入 + SHA-256 清单；<br>2. 事件驱动回测引擎（虚拟时钟、次根 K 线收盘滑点 + 成交量占比撮合、再平衡死区、`ExecutionPolicy` 限价 TTL）；<br>3. 真实 `inspect_data` / `run_backtest` / `stress_test` 接入 Harness 与 SQLite `experiments` | 同一数据与规则连跑 3 次输出哈希 100% 一致；未来 10 根 K 线扰动前序订单与现金流完全不变；`NoTrade` 现金零漂移 |
| **W3** | `llm-adapter` + `offline-diagnostics` | 1. 接入 1 个真实 LLM 适配器（支持模型分层路由：强模型决策、轻模型摘要）与完整调用归档；<br>2. 行为相似度去重（比较开发窗口目标仓位序列、换手与触发时点）+ 分支探索提示；<br>3. 离线版 `diagnose_diff`（账务不变量破坏 / 双版本回测内核分歧 → 隔离脏实验） | 只给自然语言研究目标，真实 LLM 独立产出合法且非基准规则；注入费用重复扣除故障后，Agent 停止错误调参并触发 `BLOCKED_BY_ENGINE` |
| **W4** | `sealed-evaluator` + `mcp-server` + `report-ui` | 1. 独立终评进程（只读封存区间、消费 `sealed_holdout_locks`、一次红队反方自检闸门）；<br>2. 薄封装本地 MCP Server（直接挂载 `ToolRegistry`）；<br>3. 轻量只读报告页（FastAPI + 服务端模板：任务时间线、策略版本树、证据卡） | 独立终评对研究上下文零回流；重复打开已用封存集必报 `SealedHoldoutAlreadyUsedError`；外部 MCP 客户端可安全调用 `inspect_data` / `run_backtest` |
| **W5** | `m1-benchmarks` | 在 `15m/1h` BTC-USDT / ETH-USDT 上跑 1 组冻结对照实验（固定均线、随机规则、一次性提案、迭代 Agent + 故障注入消融），输出三层可靠性指标与费用报表 | `README.md` 更新实测对照表与一键离线复现命令；打 `v0.1.0` Release Tag |

---

## Milestone 2（v0.2，第 6–11 周）：实时模拟交易 Infra + OKX Demo 对账 + 真实流故障缩减

> **阶段目标**：补齐硬核交易系统能力，使项目同时具备 **AI Agent 工程** 与 **Quant Dev / 后端 Infra** 双赛道竞争力，并成为长期自用引擎底座。

| 周次 | PR / 交付模块 | 具体工程任务 | 验收门槛 |
|---|---|---|---|
| **W6–W7** | `live-market` + `risk` + `oms` + `paper-engine` | 1. OKX 公共 WS `candle1m` 实时采集、断线重叠补缺与压缩 JSONL 原始报文录制；<br>2. 完整 `risk/` 风控链（环境、行情新鲜度、敞口、回撤暂停、紧急停止）；<br>3. 崩溃安全 `oms/`（传输态与交易所态分离、发单前落库 `clOrdId`、超时先查后决）；<br>4. Paper 实时模拟运行模式 | Paper 连续运行 24 小时含 3 次主动断线：无重复发单、无未解释余额差、断线恢复后自动重建状态且不补发过时单 |
| **W8–W9** | `okx-demo-adapter` + `reconcile` | 1. OKX Demo REST/WS 适配器（区域域名白名单 + `x-simulated-trading: 1` 硬校验、共享限流预算与指数退避）；<br>2. 启动与重连协议（停新单 → 订阅私有 `orders` 并缓存 → 拉挂单/成交/余额 → 重叠窗口归并 → 二次收敛复核） | 冻结策略包可端到端追踪至 OKX Demo 成交与对账记录；主动断线重连后账本收敛至币种舍入容差内 |
| **W10–W11** | `python-replay-diff` + `demo-research-loop` | 1. 将 `experiments/replay-diff/` 升级为 Python 正式模块 `diagnostics/` + `replay/`，支持真实多流业务意图对齐、依赖感知 Delta Debugging 缩减与前缀检查点缓存；<br>2. 打通 Demo 对账异常 → 隔离模拟绩效 → 触发研究任务归因的完整闭环；<br>3. 跑留出故障注入集（重复/乱序/延迟/缺失/错币种扣费）与检查点加速基准 | 可标注异常的事件与阶段联合命中率 ≥ 90%，正常对照误报 ≤ 5%，所有回归包可断网一键重放；归档早期 Node.js 原型；打 `v0.2.0` Release Tag |

---

## Milestone 3（v0.3+，长期自用演进）：面向真实长期研究的扩展

仅在 `v0.2.0` 稳定运行后按实际交易需求逐步开启：
- **多品种组合与原生 Python 策略插件**：利用 `Strategy` 协议接入自定义多因子、统计套利或机器学习模型，增加组合级资金分配与总敞口风控。
- **OKX USDT 本位永续合约（`SWAP`）**：扩展 `InstrumentType.SWAP`、做空仓位、资金费率流水与保证金/强平风控。
- **性能与研究加速**：按实测瓶颈决定是否引入单机多进程参数扫描或对象存储行情缓存。
- **实盘闸门**：在 Demo 长期无异常对账后再单独设计实盘凭据隔离与小资金熔断开关。
