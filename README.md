# OKX Quant Agent Harness

[![Offline CI](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Yonger13/okx-quant-agent-harness/actions/workflows/ci.yml)

面向 **AI 自主策略研究、确定性验证与模拟交易** 的全栈量化运行框架（Python 3.12+，`v0.3.1`）。

项目同时面向两个目标设计：
- **AI Agent Harness + Quant Infra 工程作品集**：把研究 Agent 约束在受控 `strategy/1` DSL、原子预留预算账本、R10 提名证据门禁、一次性封存集与跨进程一致的 MCP 工具边界内，并打通 **OMS/账本崩溃安全事务 → 独立双轨迹差异定位 → Delta Debugging 最小回归包 → 阻断受污染策略修订** 的完整闭环。
- **长期可扩展的个人量化底座**：回测、Paper 与 OKX Demo 引擎共享同一套原生 `Strategy` 协议、共享 `LimitFillSimulator`（`bar-close-v2` 成交量上限/部分成交/FIFO/TTL）、`Decimal` 多币种精确账本、多来源停机隔离风控链与 SQLite 单事务 OMS，随时可接入个人手写 Python/ML 策略。

> **安全与诚实口径边界**：当前版本仅覆盖历史回测（Backtest）、本地离线/实时模拟（Paper）和 OKX 模拟盘（Demo，强制 `x-simulated-trading: 1`），**不包含真实资金实盘下单**。离线基准数据均明确区分脚本/规则基线与待测真实 LLM 组、区分加速离线回放与待测 24h 墙钟观察，不构成实盘盈利承诺。

---

## 总体架构

```text
User Mission ──▶ Harness (Protocol Lock / Atomic Budget / Mission Bindings / Evidence Store / MCP / Read-Only UI)
                     │                                            ▲
                     ▼                                            │ Rich Observations, Compiler Errors,
         Research Agent (LLM Routing / Recorded / Rule)           │ Parent DSL Diff & Reliability Scorecard
                     │                                            │
                     ▼                                            │
         strategy/1 DSL Compiler ──(AST caps / no-lag / hash)──▶ Native Strategy Protocol
                                                                  (DSL & custom Python/ML)
                                                                       │
                     ┌────────────────────────────────────────────────┴───────────────┐
                     ▼                                                                ▼
         Backtest Engine & Sealed Evaluator                              Live WS Ingestor + Multi-Source Halt Risk
         (Shared LimitFillSimulator / Bound Certs / Releases)            + Single-TX SQLite OMS/Ledger (Paper / Demo)
                     │                                                                │
                     └──────────────────▶ Exact Decimal Ledger ◀──────────────────────┘
                                                   │
                                                   ▼
                  Independent Dual-Run Diff + Prefix-Trie Adaptive CheckpointCache + Delta Debugging
```

---

## `v0.3.1` 实测结果摘要（全部可离线一键复现）

详细方法、旧版口径修正说明与分项数据见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与 [docs/benchmarks_results.json](docs/benchmarks_results.json)：

| 验证维度 | 关键实测指标 | 范围与诚实边界 |
|---|---|---|
| **代码、类型与回归门禁** | `ruff` 0 告警 · `mypy --strict` 64 文件 0 错误 · `pytest` **62/62 通过** | 含 **R01–R13**、**Issue #1 全量 4 P0 + 4 P1 + 3 P2 回归**、旧库迁移与 4 处子进程 `os._exit` 崩溃恢复测试 |
| **实验二：独立双轨迹诊断（Backtest vs Paper）** | 联合命中 **100%**（12/12） · 误报 **0%**（0/9） · 导出/重放 **100%**（12/12） | 按意图对齐、比对下单价格/方向/数量，支持换序独立意图与同意图分笔成交；与单轨迹注入（50/50）分列 |
| **实验一：故障归因消融（20 配对任务）** | 故障隔离 **100%**（4/4） · 语义误改 **0%**（0/4 vs 4/4） · 正常误停 **0%**（0/8） · 缺证暂停 **100%**（4/4） | 中性告警无标签泄露的离线规则基线；**无预置告警自主发现与真实 LLM 组待注入 API Key 后补测** |
| **实验三：有界 Prefix-Trie 自适应缓存剖析** | 短轨迹（17 事件）自动跳过 **10.82 ms**（17.9 KB）；长轨迹（136 事件）P50 **34.38 ms（-10.9%）** / 重放事件 **-46.9%** | 5 轮交替计时 + 有界索引验证（250/1,000 轨迹不泄露）；含首分歧、终态与回归包全文等价性校验 |
| **加速离线 Paper 断线恢复演练** | **1,440 根合成 1m K 线** · **3/3 次断线恢复** · 账务违背 **0** · 独立轨迹重放与终态 SHA-256 完全一致 | 加速离线演练；**真实连续 24 小时墙钟观察与实网 Demo 联调待测** |

---

## 60 秒本地快速验证

环境要求：Python 3.12+，推荐使用 [`uv`](https://docs.astral.sh/uv/)。

```bash
# 1. 安装锁定依赖（含开发与测试工具）
uv sync --frozen --extra dev

# 2. 运行全量质量门禁（62 项单测/契约/回放/R01-R13/Issue #1/子进程崩溃恢复 + 严格类型与代码规范）
uv run --frozen pytest -v tests
uv run --frozen ruff check src tests
uv run --frozen mypy

# 3. 离线体验核心功能
uv run --frozen okxq validate-dsl configs/sample_strategy.json
uv run --frozen okxq demo-ledger
uv run --frozen okxq demo-harness
uv run --frozen okxq paper-soak

# 4. 体验研究任务运行、跨进程恢复、独立 HTML 报告与只读工作台
#    okxq research run --mission <mission.json> --manifest <manifest.json> --db runtime/research.sqlite --agent iterative
#    okxq research resume --mission-id M01 --db runtime/research.sqlite
#    okxq research report --mission-id M01 --db runtime/research.sqlite --output runtime/report.html
#    okxq ui --db runtime/research.sqlite --oms-db runtime/oms.sqlite

# 5. 体验单轨迹/双轨迹差异定位、诚实极小性缩减与离线回归包重放
uv run --frozen okxq diff configs/sample_transient_trace.json
# 双轨迹独立比对：okxq diff left_trace.json --right right_trace.json
uv run --frozen okxq reduce configs/sample_transient_trace.json --output runtime/pack.json --preserve-end-equal
uv run --frozen okxq replay-case runtime/pack.json

# 6. 一键复现完整 v0.3.0 基准与剖析套件（实验一/二/三 + 策略搜索 + 加速 Paper 演练）
uv run --frozen okxq benchmark --missions 10 --seeds 3 --output docs/benchmarks_results.json
```

---

## 核心工程特性（`v0.3.0` 重点加固）

1. **交易与账务安全（R01–R04）**：
   - `RiskEngine` 多来源停机表（`MANUAL` / `RECONCILER` / `DRAWDOWN_BREAKER` / `REJECTION_BREAKER` / `OMS_CONFLICT`），对账完成仅释放本次对账实例，永不覆盖手动停机或熔断，且停机原因持久化至 SQLite。
   - `OrderManager` 将订单表、余额表、分录流水、去重集合与原始回报合并进同一 SQLite `BEGIN IMMEDIATE` 事务；超额成交或同键冲突成交在提交前由影子账本原子回滚；进程重启自动重建冻结余额与已见成交；终态 `FILLED` 永不回退并锁定准备金直至全量成交结算。
2. **评估与发布防篡改（R05、R10）**：
   - 提名必须同时具备有效 `dev`、`val`、必跑成本压力测试与通过的 `red_team_check`（受污染证据自动阻断提名）。
   - `EvaluationProtocol` 锁定收益阈值与必查项；必查项为 `NOT_RUN` 时绝不放行；`EvaluationCertificate` 通过 `certificate_sha256` 绑定策略/数据/协议/引擎版本哈希；`ReleaseRegistry` 拒绝一切未评估工作副本修改。
3. **统一成交模型与独立双轨迹诊断（R06、R11–R13）**：
   - Backtest 与 Paper 共用 `LimitFillSimulator`（`bar-close-v2`），严格执行 Bar 成交量上限、部分成交、FIFO 与 TTL；Paper 冻结精确开账快照并支持独立轨迹重放还原。
   - `compare_runs(left, right)` 对两份独立录制对称比对 `input → strategy → risk → oms → merge → ledger`；缩减器在预算耗尽时诚实返回 `unverified_budget_exhausted`（`irreducible=False`）。
4. **AI 闭环可用性与硬预算（R07–R09）**：
   - 上下文注入受限观测摘要、具体编译/校验错误位置、失败历史与父策略完整规则，并提供只读 `get_evidence`；模型调用、摘要与 JSON 解析重试在 HTTP 请求前原子预留预算（上限 1 时绝不发出第 2 次请求）；`HarnessRunner.from_db` 打通 CLI 与跨进程 `okxq mcp-serve` 的数据集和轨迹自动加载。

---

## 模块结构

```text
.
├── src/okxquant/
│   ├── domain/          # Decimal 强类型领域模型、多周期 BarInterval、ExecutionPolicy、ReplayClock
│   ├── ledger/          # 多币种精确账本、影子结构克隆、冲突成交检测、USDT/BTC 扣费与不变量自检
│   ├── market/          # OKX v5 历史回溯、原子 Parquet SHA-256 清单、WS 实时断线补缺
│   ├── strategy/        # 原生 Strategy 协议 + NoTrade / BuyAndHold / SMA 5-20 基准
│   ├── spec/            # strategy/1 DSL Schema 与 AlphaAgent AST 复杂度上限
│   ├── compiler/        # 静态类型检查、禁负滞后前视、交换律规范化哈希编译器
│   ├── engine/          # 共享 LimitFillSimulator (bar-close-v2)、回测引擎、压力测试与防前视校验
│   ├── agent/           # OpenAI 兼容强/轻模型路由（绑定原子预算门禁）与对照基准 Agent
│   ├── memory/          # dev 行为相似度去重、假设-规则对齐与 RD-Agent 分支调度器
│   ├── harness/         # 任务状态机、R07 观测上下文、R08 原子预留、R09 跨进程加载与 R10 证据门禁
│   ├── evaluation/      # 红队自检与带全摘要绑定 (certificate_sha256) 的一次性封存终评器
│   ├── registry/        # SHA-256 防篡改策略发布包（核验策略规范哈希与证书摘要）
│   ├── mcp/             # 复用 HarnessRunner.from_db 约束的 JSON-RPC 2.0 stdio MCP Server
│   ├── ui/              # 只读 FastAPI 工作台（父子 DSL 差异、证据状态、独立 /accounts 账户只读页与 HTML 报告）
│   ├── risk/            # 多来源停机隔离、精确边界判定与回撤/连拒熔断
│   ├── oms/             # 单事务 SQLite OMS+Ledger+HaltStore（崩溃恢复、终态不可回退）
│   ├── execution/       # 共享成交模型的 Paper 引擎 & OKX Demo 区域隔离/HMAC 签名/限流适配器
│   ├── reconcile/       # 启动与重连协议（仅释放自身对账实例停机 + WS/REST 归并 + 余额收敛）
│   ├── diagnostics/     # 独立双轨迹比对 compare_runs、单轨迹注入比对与 Prefix-Trie 自适应 CheckpointCache
│   ├── replay/          # 诚实极小性 Delta Debugging 与单/双轨迹 SHA-256 离线回归包重放
│   ├── benchmarks/      # 实验一（归因）、实验二（双轨迹）、实验三（缓存剖析）与策略搜索/Paper 演练
│   ├── storage/         # SQLite WAL 存储（missions / bindings / evidence / traces / budget_requests / locks）
│   └── cli/             # `okxq` 命令行入口（含 research run / resume / report、diff --right、mcp-serve、ui）
├── tests/
│   ├── unit/            # 账本、DSL 编译、行情、回测、LLM 路由与记忆单测
│   ├── contract/        # Harness 边界、独立终评、发布包、MCP 与 FastAPI UI 契约测试
│   ├── replay/          # 暂态回退缩减、检查点缓存、跨流对齐与留出集验收测试
│   └── fault/           # R01-R13 逐条回归、4 处子进程崩溃恢复、风控/OMS/Demo 对账与实验验证测试
├── configs/             # 示例策略 DSL 与暂态故障追踪样例
├── docs/                # 执行计划 (EXECUTION_PLAN.md)、基准报告 (BENCHMARKS.md) 与新旧 JSON 快照
├── experiments/         # 早期 Node.js 概念验证原型
└── OKX量化系统全项目规划.md / OKX量化Agent改进方案.md
```

---

## 文档索引

- 完整系统架构设计：[OKX量化系统全项目规划.md](OKX量化系统全项目规划.md)（交互版：[OKX量化系统全项目规划.html](OKX量化系统全项目规划.html)）
- `v0.3.0` 审查与改进方案：[OKX量化Agent改进方案.md](OKX量化Agent改进方案.md)
- 分阶段执行计划与验收清单：[docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md)
- 实测消融、双轨迹泛化与缓存剖析报告：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)
