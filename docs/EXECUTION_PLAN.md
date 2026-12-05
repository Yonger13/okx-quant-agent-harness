# OKX Quant Agent Harness — 分阶段执行计划与验收状态

本文档记录项目从 `v0.1.0` → `v0.2.0` → `v0.3.0` 的工程演进与实测验收状态，明确区分**已离线闭环验收项**与**需真实 API Key / 真实墙钟观察 / 用户授权的待测项**。

---

## Milestone 1（`v0.1.0`，已完成）：离线自主研究底座

- 原生 `Strategy` 协议 + 带 AlphaAgent AST 复杂度上限与交换律规范哈希的 `strategy/1` DSL 编译器；
- MCP 兼容服务端 `ToolRegistry`、SQLite WAL 状态持久化、一次性封存集锁与 `Decimal` 精确多币种账本；
- OKX v5 公开行情历史回溯、原子 Parquet SHA-256 清单、事件驱动回测与压力测试套件。

---

## Milestone 2（`v0.2.0`，已完成）：模拟交易 Infra、Demo 对账与回放缩减

- Live WS 实时 K 线录制与断线重叠补缺、风控链、SQLite OMS、Paper 模拟引擎与 OKX Demo 区域隔离/HMAC 签名适配器；
- 启动/重连对账器、Python 正式版多阶段差异定位、Delta Debugging 回归包导出与离线重放；
- 本地只读 FastAPI 工作台与 stdio JSON-RPC 2.0 MCP Server。

---

## Milestone 3（`v0.3.0`，已完成离线工程闭环）：审查缺陷修复（R01–R13）与实证实验升级

针对 [OKX量化Agent改进方案.md](../OKX量化Agent改进方案.md) 中的 6 个工作包（A–F）和 13 项代码审查缺陷（R01–R13）全部完成重构与自动化回归验收：

| 工作包 | 覆盖缺陷 / 目标 | 核心改造 | 验收状态 |
|---|---|---|---|
| **A · 基线固定与口径修正** | 固定 `v0.2.0` 基准快照，纠正 5 项旧口径 | 存档 [benchmarks_v0.2.0_baseline.json](benchmarks_v0.2.0_baseline.json)，重写指标统计与全部文档说明 | **已完成** |
| **B · 交易与账务安全** | **R01–R04** + 4 处中断恢复 | 多来源停机隔离表（SQLite 持久化）、OMS+Ledger 单事务提交与影子回滚、重启自动重建冻结账本与去重集合、终态不可回退与准备金保持 | **已完成**（含 4 处真实子进程 `os._exit(137)` 崩溃恢复 + 重复回报测试） |
| **C · 评估与发布绑定** | **R05、R10** | 收益阈值与必查项锁入 `EvaluationProtocol`、`NOT_RUN` 必查项不放行、`certificate_sha256` 全摘要绑定、发布核验策略规范哈希、提名强制 `dev+val+stress+red_team` 且拦截受污染证据 | **已完成**（正/负向对照全绿） |
| **D · 统一成交模型与独立双轨迹诊断** | **R06、R11–R13** | Backtest 与 Paper 共享 `LimitFillSimulator`（`bar-close-v2` 成交量上限/部分成交/FIFO/TTL）、Paper 冻结真实开账余额与独立重放、真双轨迹对称比对 `compare_runs`、`MinimalityStatus` 诚实报告 | **已完成**（实验二 Backtest vs Paper 12/12 命中、0/9 误报、3/3 暂态终态一致、3/3 复合故障） |
| **E · AI 闭环可用性、硬预算与端到端 CLI/UI** | **R07–R09** + `research` 命令 + `/accounts` | 富观测摘要/具体错误位置/父规则注入 + `get_evidence`、请求前原子预算预留（含重试/超时未知账单）、`HarnessRunner.from_db` 跨进程自动加载、新增 `okxq research run/resume/report` 与工作台父子 DSL diff + 只读 `/accounts` | **已完成**（含真实跨进程 `okxq mcp-serve` 子进程回测验证） |
| **F · 三项实证实验与缓存优化** | 实验一、实验二、实验三 | 实验一（20 配对任务诚实语义误改统计）、实验二（独立双轨迹泛化）、实验三（Prefix-Trie 稀疏 `stride=4` 自适应缓存：短轨迹 10.06 ms 自动跳过，长轨迹 29.85 ms 实现 **-15.4%** 墙钟加速且输出位级一致） | **已完成离线部分**（全量 `pytest` 49/49、`ruff` 0、`mypy --strict` 0） |

---

## Milestone 3.1（`v0.3.1`，已完成 Issue #1 复审闭环）：模块联动加固与旧库迁移

针对 [GitHub Issue #1](https://github.com/Yonger13/okx-quant-agent-harness/issues/1) 的全部 **4 项 P0 + 4 项 P1 + 3 项 P2** 问题逐项闭环并新增 13 项回归与正/负向验收测试（总计 **62/62 通过**）：

- **P0-1 对账编号解析与未结明细守门**：对账按 `(env, inst_id)` 解析本地 `clOrdId` 与交易端 `ordId`，统一走 OMS 单事务成交与 WS/REST 跨编号去重；陌生成交入待核对队列并触发 `OMS_CONFLICT` 停机；存在未结明细（`unsettled_qty > 0`）或待核对队列非空时禁止恢复新单。
- **P0-2 风控停机实时同步**：`RiskEngine` 统一从共享持久化 `HaltStore` 实时同步活跃停机状态，OMS 冲突停机在重启前即刻阻断下一笔合法新单，跨进程一致且保留多来源隔离。
- **P0-3 按任务绑定数据与终评前置校验**：`HarnessRunner` 改为按 `mission_id` 隔离数据绑定，Parquet 发布按 `dataset_id` 分目录防互相覆盖；`SealedHoldoutEvaluator` 在占用一次性封存锁**之前**核对数据 ID、内容摘要与文件 SHA-256，校验失败绝不浪费封存机会。
- **P0-4 全链路证据隔离与提名撤销**：隔离版本时在同一事务中撤销活跃提名；`submit_strategy`/`finish` 递归核验全部引用及上游证据有效状态（只读 `get_evidence` 仍可排查）；终评前与发布前复核撤销/隔离状态，独立分支可继续推进。
- **P1-1 旧版 OMS 数据库检测与备份迁移**：启动前检测 v1 Schema 并抛 `LegacyOmsSchemaError`；提供 `OrderManager.migrate_legacy_db` 自动备份并保守保留冻结金额、入待核对队列与启用迁移停机。
- **P1-2 双轨迹意图对齐与下单参数比对**：`submit` 投影方向/数量/限价/有效期等实际下单参数到 OMS 快照；`compare_runs` 按业务意图对称对齐，支持独立意图换序、同意图分笔成交，非唯一 1-to-N 下单返回 `INSUFFICIENT_EVIDENCE`。
- **P1-3 研究恢复游标与动作冲突校验**：`HarnessRunner` 校验同 `action_id` 的工具与参数摘要（异内容报 `ACTION_ID_CONFLICT`），上下文暴露持久化步号与检查状态使恢复推进无重复。
- **P1-4 统一截止时间门禁**：`execute_action` 统一拦截过期任务的写研究动作（覆盖 MCP 路径），同时保留只读查询。
- **P2-1/2/3 基准公正性与缓存索引有界化**：统一固定 SMA 组的 `min_trades` 准入门禁并标为直接回测参照；去除故障归因告警中的 `task_class` 标签泄露并从持久化日志分列提出/拦截/接受语义修订；为 `CheckpointCache` 全部索引结构施加硬上限并扩展完整 `RegressionPack` 语义等价校验。

---

## 显式待测与后续准入清单（严禁与离线结果混谈）

以下项目依赖真实外部凭据、真实连续时间观察或用户授权，当前显式标为 **待测**：

- [ ] **真实 LLM 模型对照实验**：注入真实 API Key 后，按实验一同配对协议对比同模型开/关双轨迹工具的误改率、成本、失败样例与可审计修订链路（当前离线仅覆盖确定性规则基线）；
- [ ] **连续 24 小时墙钟 Paper 观察**：接入实时行情流运行真实 24 小时墙钟观测，记录真实起止时间、网络缺口、重连与未决订单（离线 1,440 根合成分钟线仅作加速恢复演练）；
- [ ] **受控 OKX Demo 实网联调**：在取得用户显式授权并配置 Demo API 环境变量后，执行小额度模拟盘端到端联调与连续对账确认；
- [ ] **个人自用扩展（按需）**：接入自定义 Python/ML 多因子策略、多品种组合分配与永续合约（`SWAP`）模块。
