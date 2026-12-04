# OKX Quant Agent Harness

[![Offline CI](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml)

面向 **AI 自主策略研究、确定性验证与模拟交易** 的全栈量化运行框架（Python 3.12+，`v0.2.0`）。

项目同时面向两个目标设计：
- **AI Agent Harness + Quant Infra 工程作品集**：把研究 Agent 约束在受控 DSL、预算账本、一次性封存集与 MCP 服务端工具边界内，并构建了从 **OMS/账本对账故障 → Delta Debugging 最小回归包 → 阻断错误策略调参** 的完整闭环。
- **长期可扩展的个人量化底座**：回测、Paper 与 OKX Demo 引擎共享同一套原生 `Strategy` 协议、多周期行情（`1m/5m/15m/1h/4h`）、`Decimal` 多币种精确账本、风控链与崩溃安全 OMS，随时可接入个人手写 Python/ML 策略。

> **安全与范围边界**：当前版本仅覆盖历史回测（Backtest）、本地实时模拟（Paper）和 OKX 模拟盘（Demo，强制 `x-simulated-trading: 1`），**不包含真实资金实盘下单**。离线基准测试不构成真实市场盈利承诺。

---

## 总体架构

```text
User Mission ──▶ Harness (Protocol Lock / Budget / SQLite WAL / MCP Server / Read-Only UI)
                     │                                            ▲
                     ▼                                            │ Observations, Behavioral Dedup,
         Research Agent (LLM Routing)                             │ Branch Scheduler & Reliability Scorecard
                     │                                            │
                     ▼                                            │
         strategy/1 DSL Compiler ──(AST caps / no-lag / hash)──▶ Native Strategy Protocol
                                                                 (DSL & custom Python/ML)
                                                                      │
                     ┌────────────────────────────────────────────────┴───────────────┐
                     ▼                                                                ▼
         Backtest Engine & Sealed Evaluator                              Live WS Ingestor + Risk + Crash-Safe OMS
         (Stress Suite / Anti-Lookahead / Releases)                      (Paper 24h Engine / OKX Demo Reconciler)
                     │                                                                │
                     └──────────────────▶ Exact Decimal Ledger ◀──────────────────────┘
                                                   │
                                                   ▼
                            Replay-Diff Diagnostics + Prefix Checkpoint Cache + Delta Debugging
```

---

## 实测结果摘要（全部可离线一键复现）

详细数据与方法见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与原始结果 [docs/benchmarks_results.json](docs/benchmarks_results.json)：

| 验证维度 | 关键实测指标 | 说明 |
|---|---|---|
| **代码与类型质量** | `ruff` 0 告警 · `mypy --strict` 63 文件 0 错误 · `pytest` **34/34 通过** | 覆盖单元、契约、回放与故障注入四类测试 |
| **回放差异诊断留出集（70 例）** | 事件+阶段联合命中 **100%**（50/50） · 误报 **0%**（0/20） · 回归包重放 **100%** | 仅比终态仅检出 80%（漏掉全部 10 例暂态 OMS 回退） |
| **Delta Debugging + 检查点缓存** | 依赖剪枝减少 **38.9%** 尝试（226→138） · 缓存减少 **45.01%** 重放事件（822→452） | 108 次缓存命中，与全量重放输出 **100% 一致** |
| **故障归因消融（10 隐藏标签任务）** | 故障隔离率 **100%**（6/6） · 误停 **0%** · 错误改策略 **0 次**（对照组 **48 次**） | 模型调用减少 **47.5%**（42 vs 80） |
| **24h Paper 稳定性与断线演练** | **1,440 根 1m K 线** · **3/3 次断线恢复** · 9 根重叠补缺不发过时单 · 账务违背 **0** | 自动录制完整 `ExecutionTrace` |

---

## 60 秒本地快速验证

环境要求：Python 3.12+，推荐使用 [`uv`](https://docs.astral.sh/uv/)。

```bash
# 1. 安装依赖（含开发与测试工具）
uv sync --extra dev

# 2. 运行全量质量门禁（单元测试 / 契约测试 / 回放测试 / 故障注入 + 严格类型与代码规范）
uv run pytest -v
uv run ruff check src tests
uv run mypy

# 3. 离线体验核心功能
uv run okxq validate-dsl configs/sample_strategy.json
uv run okxq demo-ledger
uv run okxq demo-harness
uv run okxq paper-soak

# 4. 体验 Python 版暂态故障差异定位、Delta Debugging 缩减与离线回归包重放
uv run okxq diff configs/sample_transient_trace.json
uv run okxq reduce configs/sample_transient_trace.json --output runtime/pack.json --preserve-end-equal
uv run okxq replay-case runtime/pack.json

# 5. 一键复现全套消融与留出集基准实验
uv run okxq benchmark --missions 10 --seeds 3

# 6. 生成离线 Parquet 数据集并运行确定性回测 + 成本压力测试 + 防前视检验
uv run okxq data fetch --synthetic --dataset-id sample_btc_15m --bar 15m --count 240
uv run okxq backtest --manifest runtime/data/manifests/sample_btc_15m.json --strategy configs/sample_strategy.json --stress --check-lookahead

# 7. 查看 MCP 工具 Schema（或通过 `okxq mcp-serve` / `okxq ui` 启动本地 MCP 与只读工作台）
uv run okxq export-mcp-tools
```

---

## 模块结构

```text
.
├── src/okxquant/
│   ├── domain/          # Decimal 强类型领域模型、多周期 BarInterval、ExecutionPolicy、ReplayClock
│   ├── ledger/          # 多币种精确账本、冻结/解冻、USDT/BTC 扣费、跨流幂等与不变量自检
│   ├── market/          # OKX v5 历史回溯、冲突/缺口校验、原子 SHA-256 Parquet、WS 实时断线补缺
│   ├── strategy/        # 原生 Strategy 协议 + NoTrade / BuyAndHold / SMA 5-20 基准
│   ├── spec/            # strategy/1 DSL Schema 与 AlphaAgent AST 复杂度上限定义
│   ├── compiler/        # 静态类型检查、禁止负滞后前视、交换律规范化哈希与编译器
│   ├── engine/          # 确定性事件驱动回测引擎、成本/延迟压力测试与未来扰动防前视校验
│   ├── agent/           # OpenAI 兼容强/轻模型路由适配器、调用归档与对照基准 Agent
│   ├── memory/          # dev 窗口行为相似度去重、假设-规则对齐检查与 RD-Agent 分支调度器
│   ├── harness/         # 任务状态机、MCP 兼容 ToolRegistry、预算截断与三层可靠性评分卡
│   ├── evaluation/      # 提名红队自检闸门与独立一次性封存终评器（EvaluationCertificate）
│   ├── registry/        # SHA-256 防篡改策略发布包与 Paper → Demo 晋升校验
│   ├── mcp/             # 复用服务端约束的 JSON-RPC 2.0 本地 stdio MCP Server
│   ├── ui/              # 只读本地 FastAPI 任务工作台与策略卡页面（默认仅监听 127.0.0.1）
│   ├── risk/            # 第 11 节全链路风控、精确边界判定、回撤/连拒熔断与紧急停止
│   ├── oms/             # SQLite 崩溃安全 OMS（传输态/交易所态分离、防暂态回退、迟到成交补账）
│   ├── execution/       # Paper 实时/24h 压测引擎 & OKX Demo 区域隔离/HMAC 签名/限流适配器
│   ├── reconcile/       # 第 12 节启动与重连协议（私有 WS 缓冲 + REST 挂单/成交归并 + 余额收敛）
│   ├── diagnostics/     # 多阶段逐事件差异引擎、跨流业务意图对齐与前缀检查点缓存
│   ├── replay/          # 依赖感知 Delta Debugging 缩减与 SHA-256 离线回归包重放
│   ├── benchmarks/      # 第 05/14/16 节全套消融与留出集基准执行器
│   ├── storage/         # SQLite WAL 存储（missions / versions / tool_calls / experiments / holdout locks）
│   └── cli/             # `okxq` 命令行入口
├── tests/
│   ├── unit/            # 账本、DSL 编译、行情、回测、LLM 路由与记忆单测
│   ├── contract/        # Harness 边界、崩溃恢复、独立终评、发布包、MCP 与 FastAPI UI 契约测试
│   ├── replay/          # 暂态回退缩减、检查点缓存、跨流对齐与 70 例留出集验收测试
│   └── fault/           # 风控边界、OMS 崩溃恢复、24h Paper 断线压测、OKX Demo 对账与归因消融测试
├── configs/             # 示例策略 DSL 与暂态故障追踪样例
├── docs/                # 执行计划 (EXECUTION_PLAN.md) 与基准实测报告 (BENCHMARKS.md)
├── experiments/         # 早期 Node.js 离线差异回放概念验证原型（已由 Python 正式模块接管）
└── OKX量化系统全项目规划.md / .html
```

---

## 文档索引

- 完整系统架构设计：[OKX量化系统全项目规划.md](OKX量化系统全项目规划.md)（交互演示版：[OKX量化系统全项目规划.html](OKX量化系统全项目规划.html)）
- 分阶段执行计划与完成清单：[docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md)
- 实测消融与留出集评测报告：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)
