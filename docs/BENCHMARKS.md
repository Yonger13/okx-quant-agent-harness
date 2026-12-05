# Benchmarks, Ablations & Profiling Report (`v0.3.1`)

所有离线实测数据均由 `uv run --frozen okxq benchmark --missions 10 --seeds 3 --output docs/benchmarks_results.json` 在本地独立运行生成，原始结果存档于 [docs/benchmarks_results.json](benchmarks_results.json)；旧版基线快照固定存档于 [docs/benchmarks_v0.2.0_baseline.json](benchmarks_v0.2.0_baseline.json)（生成自提交 `97c5ca8`）。

> **诚实口径声明**：本报告中的所有离线对照实验均基于确定性合成数据与脚本/规则基线，用于验证**账务一致性、故障定位泛化能力、性能开销边界与防过拟合护栏**。**真实 LLM 费用对比、连续 24 小时墙钟 Paper 观察、真实 OKX Demo 网络联调及真实市场盈利能力均标为待测**，不与离线结果混谈。

---

## 0. 对 `v0.2.0` 旧指标口径的公开修正

依据代码审查与复测结果，我们在 `v0.3.0` 中纠正了 5 项旧表述并重写了对应统计代码：

| `v0.2.0` 旧表述 | 事实核查与 `v0.3.0` 修正口径 |
|---|---|
| 避免 48 次错误修改 | 旧统计把故障对照任务中全部 48 次 `next_action()`（查行情 6 + 提交 12 含首版 + 回测 24 + 结束 6）均计为误改；`v0.3.0` 改为**仅统计故障未解决期间基于受污染证据提出语义变化的子策略修订**，并单列分工具计数 |
| 模型调用下降 47.5% | 旧数字为 10 个脚本任务的工具动作计数（80 → 42），并非真实 LLM API 账单；`v0.3.0` 改为显式报告 `total_tool_actions` 与 `per_tool_action_counts`，真实模型组单列为**待测** |
| 故障定位命中 50/50 | 仅覆盖五类预置故障的单轨迹注入测试；`v0.3.0` 新增**独立双轨迹录制实验（实验二）**并与单轨迹注入结果**严格分开报告** |
| 多轮策略研究有效 | `v0.2.0` 合成样本验证窗口恰好落在单调下跌段，单次与多轮均得 700.27 bps；`v0.3.0` 扩至双周期行情并分开报告提名率、通过率与条件收益，同时明确**合成离线目录基线不证明真实市场 Alpha** |
| Paper 连续稳定 24 小时 | 实为**加速离线回放 1,440 根合成分钟线**并恢复 3 次注入断线；真实连续 24 小时墙钟运行单列为**待测** |

---

## 1. 实验一：故障归因消融（20 个配对任务，独立双轨迹诊断）

覆盖 5 类任务各 4 个（正常 4 + 策略表现不佳 4 + 内部账务/OMS 故障 4 + 外部价差 4 + 采集缺口 4，共 20 个配对任务）。`diagnose_diff` 在全部任务上执行**独立左右双轨迹比对（R06）**，并严格遵守 **R10 提名证据门禁**。

- **执行模式**：`deterministic_rule_scripted`（规则基线组 · 中性告警无标签泄露 `given_neutral_alert_no_label_leakage`）
- **无预置告警自主发现与真实 LLM 组**：**待测**（需注入真实 API Key 后按同配对协议运行）

| 指标 | Fault-Aware Rule Agent | No-Diagnostics Rule Agent | 口径说明 |
|---|---:|---:|---|
| 内部故障隔离率 | **100.0%**（4/4） | 0.0%（0/4） | 检出内部差异并转 `BLOCKED_BY_ENGINE` |
| 故障任务语义误改率（主指标） | **0.0%**（0/4） | 100.0%（4/4） | 分子：故障未解时提出 ≥1 次语义变化子策略的任务数 |
| 语义子策略提出 / 拦截 / 接受次数 | **0 / 0 / 0** | 4 / 0 / 4 | 从 Harness 持久化 `tool_calls` 日志严格统计 |
| 正常与策略失效任务误停率 | **0.0%**（0/8） | 0.0%（0/8） | 防止靠全面停机刷分 |
| 外部价差任务误停率 | **0.0%**（0/4） | 0.0%（0/4） | 准确归因 `DIFFERENT_INPUT`，不误判系统故障 |
| 采集缺口任务正确暂停率 | **100.0%**（4/4） | 0.0%（0/4） | 缺证时转 `INSUFFICIENT_EVIDENCE`，拒绝盲改 |
| 服务端工具动作总数（非真实 LLM 账单） | **168** | 240 | 完整分工具计数见下表 |

**分工具动作计数明细**：
- `fault_aware_rule_agent`（168 次）：`diagnose_diff=20`、`inspect_data=12`、`submit_strategy=24`、`run_backtest=48`、`stress_test=24`、`red_team_check=24`、`finish=16`
- `no_diagnostics_rule_agent`（240 次）：`inspect_data=20`、`submit_strategy=40`、`run_backtest=80`、`stress_test=40`、`red_team_check=40`、`finish=20`

---

## 2. 实验二：独立双轨迹诊断泛化测试（Backtest vs Paper）

同一份冻结 K 线与同一共享成交模型（`LimitFillSimulator`, `bar-close-v2`）、同一开账余额（`USDT=1000`）下，**分别独立运行** `BacktestEngine.run_with_trace()` 与 `PaperTradingEngine`，保留两份独立录制，通过 `compare_runs(left, right)` 评测 3 组种子 × 7 类场景（12 例故障 + 9 例对照）：

| 场景类别 | 性质 | 命中 / 总数 | 说明 |
|---|---|---:|---|
| `clean_equal`（纯回测 vs 纯 Paper） | 对照 | **3/3** | 独立运行结果 `EQUAL`，期末权益与各币种余额完全一致 |
| `duplicate_fill`（WS+REST 重复回报） | 内部故障 | **3/3** | 精准定位至重复事件 + `MERGE` 阶段 |
| `fee_currency_error`（跨币种 BTC 扣费错记 USDT） | 内部故障 | **3/3** | 精准定位至首笔买单成交 + `LEDGER` 阶段 |
| `transient_oms_regression_end_equal`（终态一致但中途回退） | 内部故障 | **3/3** | `end_diff == False` 时仍精准捕获 `OMS` 阶段暂态回退 |
| `unseen_compound_risk_before_ledger`（未调试复合故障） | 内部故障 | **3/3** | 复合故障下优先定位上游 `RISK` 而非下游 `LEDGER` |
| `gap_incomplete_capture`（WS 断档不完整） | 对照 | **3/3** | 诚实返回 `INSUFFICIENT_EVIDENCE`，不误报内部故障 |
| `external_fill_price_diff`（+25 USDT 外部成交价差） | 对照 | **3/3** | 准确归因 `DIFFERENT_INPUT`（`INPUT` 阶段） |

**实验二汇总门槛**：
- 独立双轨迹事件+阶段联合命中率：**100.0%**（12/12，门槛 ≥ 90%）
- 对照组误报率：**0.0%**（0/9，门槛 ≤ 5%）
- 应导出回归包实际导出率：**100.0%**（12/12）
- 已导出双轨迹回归包离线重放通过率：**100.0%**（12/12）

### 附：单轨迹预置故障注入留出集（与实验二严格分列）

5 类预置注入 × 10 场景 = 50 例异常 + 20 例对照（`mode="injected"`）：
- 仅比终态检出率：**80.0%**（40/50，漏掉全部 10 例暂态 OMS 回退）
- 逐事件+阶段联合命中率：**100.0%**（50/50） · 误报率：**0.0%**（0/20） · 回归包重放：**100.0%**（50/50）

---

## 3. 实验三：`CheckpointCache` 真实耗时、内存与等价性剖析

在 `v0.2.0` 中，逐事件 `copy.deepcopy` 导致 15–21 事件短轨迹的墙钟耗时反增（18.55 ms → 60.32 ms）。`v0.3.1` 将其重构为 **有界精确整数 Prefix-Trie + 轻量结构克隆 `Ledger.clone(copy_journal=False)` + 稀疏步长 `stride=4` + 入口自适应长度阈值 `min_events_to_enable=64`**，并对状态表、前缀边、事件索引与根索引全部施加硬上限（`max_index_entries`）。

以下为本机 Windows / Python 3.12.14 环境下 **5 轮交替计时**（`time.perf_counter()`）与独立 `tracemalloc` 峰值内存实测（计时仅代表本次硬件与样本）：

### A. 短轨迹负载（5 条追踪，均值 17.2 事件）

| 缓存策略 | P50 耗时 (ms) | P95 耗时 (ms) | 峰值内存 (KB) | 重放事件数 | 缓存命中 | 完整语义等价 |
|---|---:|---:|---:|---:|---:|---|
| `disabled`（完整重放） | 11.163 | **11.412** | **17.58** | 411 | 0 | 基准 |
| `every_step_stride1`（每步保存） | 11.540 | 13.232 | 371.38 | 226 | 54 | **完全一致** |
| `sparse_stride4`（每 4 步保存） | 11.497 | 12.122 | 188.27 | 294 | 26 | **完全一致** |
| **`adaptive_stride4_min64`（默认）** | **10.815** | 12.231 | **17.89** | 411 | 0 | **完全一致** |

### B. 长轨迹负载（3 条追踪，均值 136.0 事件）

| 缓存策略 | P50 耗时 (ms) | P95 耗时 (ms) | 峰值内存 (KB) | 重放事件数 | 缓存命中 | 完整语义等价 |
|---|---:|---:|---:|---:|---:|---|
| `disabled`（完整重放） | 38.590 | **39.483** | **26.77** | 2,490 | 0 | 基准 |
| `every_step_stride1`（每步保存） | 43.088 | 66.188 | 2,285.84 | 1,237 | 77 | **完全一致** |
| `sparse_stride4`（每 4 步保存） | 35.101 | 60.784 | 749.30 | 1,323 | 56 | **完全一致** |
| **`adaptive_stride4_min64`（默认）** | **34.378 (-10.9%)** | 57.200 | 749.30 | **1,323 (-46.9%)** | 56 | **完全一致** |

**等价性与有界内存验证（Issue #1 P2-3）**：
- 语义等价校验已覆盖：`retained_event_ids`、`minimality_status`、首分歧（`first`）、左右两侧终态（`left_end_state` / `right_end_state`）及导出 `RegressionPack` 全文与 `trace_sha256`（全部一致）；
- 长期复用索引上限实测（`max_entries=4`、`max_index_entries=16`，连续回放 250 条唯一单事件轨迹）：最终 `store_entries=4`、`trie_edges=10`、`event_index_entries=10`、`root_entries=1`（触发 `15` 次有界轮转，单元测试另覆 1,000 条唯一轨迹），杜绝索引无限增长。

---

## 4. 合成离线策略搜索消融（R05 协议锁定 + R10 完整证据门禁）

10 个冻结研究任务 × 3 种子（480 根双周期合成 15m K 线，切分 `0:180 dev / 180:330 val / 330:480 sealed`；所有提名均通过 `dev` + `val` + 成本压测 + `red_team_check` 四项 R10 门禁，封存集仅允许一次性评估）：

| 对照组 | 模式 | 总运行 | 提名率 | 统一门禁封存通过率 | 封存均值成交数 | 条件封存均值净收益 (bps) | 条件封存最大回撤 (bps) |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed SMA 5/20 Baseline | 直接回测参照 | 10 | N/A | **0.0%**（0 成交不达标） | 0.0 | 0.00 | 0.00 |
| Random DSL Search | 完整治理研究 | 30 | 100.0% | 100.0% | 2.0 | 1436.13 | 30.77 |
| One-Shot Proposal | 完整治理研究 | 30 | 100.0% | 100.0% | 2.0 | 1181.30 | 42.20 |
| Iterative Agent | 完整治理研究 | 30 | 100.0% | 100.0% | 2.0 | 1277.33 | 75.20 |

> **诚实解读**：在周期性合成波形上，随机搜索（1436.13 bps）高于预设目录迭代组（1277.33 bps），而目录迭代组高于单次组（1181.30 bps）。该离线实验验证的是 **DSL 编译、R05 协议锁定、R10 证据门禁与一次性封存锁的工程正确性**，**不构成真实市场 Alpha 证明**。

---

## 5. 加速离线 Paper 断线恢复演练（非墙钟 24h）

- **执行模式**：`accelerated_offline_replay_1440_synthetic_1m_bars`（加速离线回放 1,440 根合成 1m K 线）
- **真实 24 小时墙钟连续运行**：**待测**（需在接入真实实时行情流后记录真实起止时间、缺口与重连）
- **离线演练指标**：共享 `bar-close-v2` 成交模型 · 3/3 次注入断线恢复 · 补入 9 根重叠历史 K 线且未发过时单 · 9 笔委托 / 4 笔成交 / 0 次风控拒单 · 账务不变量违背 **0** · 导出轨迹 `complete=true`（48 条完整事件，含真实开账快照 `USDT=1000` 并可独立重放还原）

---

## 一键复现命令

```bash
uv sync --frozen --extra dev
uv run --frozen pytest -v tests
uv run --frozen ruff check src tests
uv run --frozen mypy
uv run --frozen okxq benchmark --missions 10 --seeds 3 --output docs/benchmarks_results.json
```
