# OKX Quant Agent Harness — 分阶段具体执行计划与完成状态

本文档面向 **双目标（求职作品集 + 长期自用量化框架）**，记录项目 3 个里程碑的工程交付与验收门槛。**Milestone 1（v0.1）与 Milestone 2（v0.2）全部核心代码、离线测试与基准实测已交付并验收通过。**

---

## v0.1 代码契约固化的 3 条核心机制（已完成）

1. **原生 `Strategy` 协议 + 带 AlphaAgent 复杂度上限的 `strategy/1` DSL 编译器**
   - 统一确定性协议 `Strategy.on_bar(ctx) -> TargetAllocation | None`（支持 `1m/5m/15m/1h/4h`），AI 编译出的 `CompiledDslStrategy` 与手写 Python/ML 策略无缝共用引擎。
   - 白名单算子、静态类型检查、禁止 `lag <= 0` 前视、`ComplexityLimits`（最大深度/节点数/参数数）、交换律规范化哈希去重，并内置 `cooldown_bars`、`stop_loss_bps`、`trailing_stop_bps` 与 `ExecutionPolicy`（`limit_offset_bps` / TTL / 再平衡死区）。
2. **MCP 兼容的服务端受控工具协议 + SQLite 崩溃恢复 + 封存集硬锁**
   - `ToolRegistry` 集中校验参数（`extra="forbid"`）并直接通过 `HarnessMcpServer` 挂载为 JSON-RPC 2.0 MCP Server。
   - `SQLiteHarnessStore` 实现 `(mission_id, action_id)` 幂等恢复、硬预算截断与跨任务 `sealed_holdout_locks`。
3. **FinRelBench 三层可靠性评测 + Decimal 精确账本与不变量自检**
   - `ReliabilityScorecard` 从可执行率、边界/归因忠实度、样本外状态三层度量 Agent（Reliable Before Profitable）。
   - `Ledger` 禁用二进制浮点，支持多币种冻结/解冻、计价币与基础币扣费、跨渠道成交幂等与 `check_invariants()`。

---

## Milestone 1（v0.1，已完成）：离线自主研究闭环

| 周次 | 交付模块 | 实现状态 | 实测验收结果 |
|---|---|---|---|
| **W1** | `domain/`、`ledger/`、`strategy/`、`spec/`、`compiler/`、`harness/`、`storage/`、`cli/` | **已完成** | 第 11 节 USDT/BTC 扣费手算精确匹配；非法 DSL、负滞后前视与封存越权 100% 拦截 |
| **W2** | `market/`（OKX REST 回溯 + 原子 Parquet SHA-256 清单）、`engine/`（事件回测 + 压力测试 + 未来扰动校验） | **已完成** | 3 次重复运行 `normalized_output_hash` 100% 一致；未来 10 根扰动前序订单/成交/净值零变化 |
| **W3** | `agent/`（OpenAI 兼容强/轻模型路由与归档）、`memory/`（dev 行为相似度去重、假设对齐、RD-Agent 分支调度）、离线 `diagnose_diff` | **已完成** | 故障注入隔离率 **100%**（6/6）、误停率 **0%**、错误改策略次数 **0**（对照组 48 次） |
| **W4** | `evaluation/`（红队自检 + 独立封存终评）、`registry/`（不可变 Paper/Demo 发布包）、`mcp/`（JSON-RPC 2.0 MCP Server）、`ui/`（只读 FastAPI 工作台） | **已完成** | 跨任务重查封存集必报 `SealedHoldoutAlreadyUsedError`；MCP 继承完全一致边界；UI HTML 严格防 XSS |
| **W5** | `benchmarks/`（10 任务 × 3 种子策略对照 + 故障归因消融）与 [BENCHMARKS.md](BENCHMARKS.md) | **已完成** | 已生成离线可复现基准报告 [benchmarks_results.json](benchmarks_results.json) |

---

## Milestone 2（v0.2，已完成）：实时模拟交易 Infra + OKX Demo 对账 + Python 回放缩减

| 周次 | 交付模块 | 实现状态 | 实测验收结果 |
|---|---|---|---|
| **W6–W7** | `market/live.py`（WS `candle1m` Gzip 原始录制 + 断线重叠补缺）、`risk/`（第 11 节精确边界与回撤熔断）、`oms/`（SQLite 崩溃恢复、传输态/交易所态分离、防暂态回退）、`execution/paper/` | **已完成** | 24 小时（1,440 根 1m）+ 3 次主动断线演练 100% 恢复，补入历史不发过时单，账务不变量违背 **0** |
| **W8–W9** | `execution/okx_demo/`（区域域名白名单 + `x-simulated-trading: 1` 硬校验 + HMAC-SHA256 签名 + 校时门禁 + 预留配额限流）、`reconcile/`（启动/重连 WS+REST 归并与余额收敛） | **已完成（Mock 契约全绿；真实 Demo 账户联调需运行时注入个人 Demo 密钥）** | 覆盖 HTTP 200 单项 `sCode` 失败、时钟偏移阻断、未知订单先查后决、无初始挂单快照归并与余额差异拦截 |
| **W10–W11** | `diagnostics/` + `replay/`（Python 正式版多阶段比对、跨流业务意图对齐、依赖感知 Delta Debugging、前缀检查点缓存、SHA-256 离线回归包） | **已完成** | 70 例留出集联合命中率 **100%**（≥90%）、误报 **0%**（≤5%）、回归包重放 **100%**；检查点缓存减少 **45.01%** 重放事件且输出 100% 一致 |

---

## Milestone 3（v0.3+，长期个人自用演进 — 按需扩展）

核心工程框架已完整稳定，后续按个人真实研究与交易需求增量扩展：
- 接入个人自定义 Python/ML 多因子策略（直接实现 `Strategy` 协议，无需改动引擎）；
- 使用个人 OKX Demo API 凭据（通过环境变量注入，绝不入库）运行真实网络联调与长期 Demo 挂机；
- 多品种组合分配（Portfolio Allocator）与 OKX USDT 本位永续合约（`SWAP`：做空、资金费率、保证金/强平风控）；
- 在 Demo 长期无对账异常后，再单独设计隔离的小资金实盘出口。
