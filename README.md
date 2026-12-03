# OKX Quant Agent Harness

[![Offline CI](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml)

面向 **AI 自主策略研究、确定性验证与模拟交易** 的量化运行框架（Python 3.12+）。

项目同时服务于两个目标：
- **可证伪的 AI Agent + Quant Infra 工程实践**：把研究 Agent 限制在受控 DSL、预算账本、封存测试集和服务端工具边界内，并通过回放差异诊断让 Agent 区分“策略无效”与“执行/账本故障”。
- **长期可扩展的个人量化底座**：底层交易与回测引擎面向原生 `Strategy` 协议设计，AI 编译出的受限 DSL 与个人手写的 Python/ML 策略共用同一套多周期行情、风控、OMS 与精确账本。

> **当前进度（`v0.1.0-alpha` — W1 契约底座 + W2 行情与确定性回测引擎已落地）**
> - **W1 已完成**：Domain 强类型模型、Decimal 多币种精确账本、原生 `Strategy` 协议与基准策略、带 AlphaAgent 复杂度上限的 `strategy/1` DSL 编译器、受控 Harness 状态机、MCP 兼容工具注册表、SQLite 持久化与封存集防重查锁。
> - **W2 已完成**：OKX v5 公共历史 K 线分页回溯、冲突/缺口校验、原子每日 Parquet + SHA-256 清单验证、确定性事件驱动回测引擎（次根撮合/滑点/成交量占比/TTL/再平衡死区）、成本与延迟压力测试、未来 10 根 K 线扰动防前视验证，以及真实 `inspect_data` / `run_backtest` / `stress_test` 接入 Harness。
> - 完整架构规划见 [OKX量化系统全项目规划.md](OKX量化系统全项目规划.md)，分阶段详细落地计划见 [docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md)。
> - 首版仅覆盖历史回测、本地实时模拟（Paper）和 OKX 模拟盘（Demo），**不包含真实资金实盘下单**。

---

## 核心架构与 v0.1 固化的 3 条契约

```text
User Mission ──▶ Harness (Protocol Lock / Budget / SQLite / MCP Tool Registry)
                     │                                      ▲
                     ▼                                      │ Observations &
              Research Agent ──▶ strategy/1 DSL Compiler    │ Reliability Scorecard
                                      │ (AST caps, no-lag)  │
                                      ▼                     │
                             Native Strategy Protocol ──▶ Backtest / Paper / Demo Engine
                             (DSL & custom Python)          │
                                                            ▼
                                                 Exact Decimal Ledger + Replay-Diff Diagnostics
```

1. **原生 `Strategy` 协议 + 带复杂度上限的 `strategy/1` DSL 编译器**（`src/okxquant/strategy/`, `spec/`, `compiler/`）
   - 白名单算子、静态类型校验、严格禁止 `lag <= 0` 防前视、自动推导预热长度；
   - 引入 AlphaAgent 风格的 AST 复杂度约束（最大深度、节点数、自由数值参数数）与交换律规范化哈希去重；
   - 内置 `cooldown_bars`、`stop_loss_bps`、`trailing_stop_bps` 以及 `ExecutionPolicy`（限价偏移、TTL、再平衡死区），默认支持 `1m/5m/15m/1h/4h` 多周期。
2. **MCP 兼容的服务端受控工具协议 + 封存集硬锁**（`src/okxquant/harness/`, `storage/`）
   - `ToolRegistry` 集中执行 `extra="forbid"` 参数校验与权限域检查，并直接导出标准 MCP Tool JSON Schema；
   - SQLite WAL 持久化实现 `(mission_id, action_id)` 崩溃幂等恢复、预算硬截断与跨任务 `sealed_holdout_locks`（禁止换任务名重复偷看封存测试集）。
3. **FinRelBench 三层可靠性评测 + Decimal 精确账本**（`src/okxquant/ledger/`, `harness/models.py`）
   - 账本禁用二进制浮点，完整覆盖冻结/解冻、USDT 计价币扣费与 BTC 基础币扣费、跨渠道成交去重与 `check_invariants()` 异常检测；
   - `ReliabilityScorecard` 从可执行率、边界/归因忠实度与样本外状态三层评测 Agent（Reliable Before Profitable）。

---

## 60 秒本地快速验证

环境要求：Python 3.12+，推荐使用 [`uv`](https://docs.astral.sh/uv/)。

```bash
# 1. 安装依赖（含开发与测试工具）
uv sync --extra dev

# 2. 运行离线单元测试、契约测试、代码规范与严格类型检查
uv run pytest
uv run ruff check src tests
uv run mypy

# 3. 运行离线 CLI 验证
uv run okxq validate-dsl configs/sample_strategy.json
uv run okxq demo-ledger
uv run okxq demo-harness
uv run okxq export-mcp-tools

# 4. 生成离线 Parquet 数据集并运行确定性回测 + 成本压力测试 + 防前视检验
uv run okxq data fetch --synthetic --dataset-id sample_btc_15m --bar 15m --count 240
uv run okxq backtest --manifest runtime/data/manifests/sample_btc_15m.json --strategy configs/sample_strategy.json --stress --check-lookahead
```

另附早期离线差异回放与事件缩减概念验证原型（Node.js 18+，无第三方依赖）：

```bash
node experiments/replay-diff/demo.mjs replay experiments/replay-diff/evidence/temporary-regression.json
```

---

## 目录结构

```text
.
├── src/okxquant/
│   ├── domain/       # Decimal 领域模型、多周期 BarInterval、ExecutionPolicy、ReplayClock
│   ├── market/       # OKX v5 历史 K 线回溯、缺口/冲突校验、原子 Parquet + SHA-256 清单
│   ├── ledger/       # 多币种精确账本、冻结/解冻、跨流成交幂等与不变量自检
│   ├── strategy/     # 原生 Strategy 协议 + NoTrade / BuyAndHold / SMA 5-20 基准
│   ├── spec/         # strategy/1 DSL Schema 与 AlphaAgent 复杂度上限定义
│   ├── compiler/     # 静态类型检查、防前视校验、规范化哈希与 DSL 编译器
│   ├── engine/       # 确定性事件驱动回测引擎、成本/延迟压力测试与未来扰动防前视校验
│   ├── harness/      # 任务状态机、MCP 兼容 ToolRegistry、预算与三层可靠性评分卡
│   ├── storage/      # SQLite WAL 持久化（含 experiments 与封存区间硬锁）
│   └── cli/          # `okxq` 命令行工具
├── tests/
│   ├── unit/         # 账本手算用例、DSL 编译器与复杂度/防前视单测
│   └── contract/     # Harness 越权拦截、崩溃幂等恢复、MCP 导出与封存锁契约测试
├── configs/          # 示例策略配置
├── docs/             # 分阶段执行计划 (EXECUTION_PLAN.md)
├── experiments/      # 离线差异回放与最小事件缩减原型 (replay-diff)
└── OKX量化系统全项目规划.md / .html
```

---

## 下一步路线图

详见 [docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md)：
- **Milestone 1（v0.1）**：OKX 历史行情采集与 Parquet 清单 → 确定性事件驱动回测引擎 → 真实 LLM 适配与行为去重 → 独立封存终评 & MCP Server → 对照实验评测报告。
- **Milestone 2（v0.2）**：实时 WS 采集与断线补缺 → 风控/OMS 崩溃恢复 → Paper 24h 压测 → OKX Demo 私有回报对账 → Python 版多流回放差异定位与 Delta Debugging 最小回归包。
- **Milestone 3（v0.3+）**：长期自用扩展（自定义 Python/ML 策略插件、多品种组合管理、USDT 永续合约支持）。
