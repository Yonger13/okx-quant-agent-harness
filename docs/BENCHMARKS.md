# Benchmarks & Ablation Evaluation Report (`v0.2.0`)

所有数据均由 `uv run okxq benchmark --missions 10 --seeds 3 --output docs/benchmarks_results.json` 在本地离线实测生成，原始 JSON 结果存档于 [docs/benchmarks_results.json](benchmarks_results.json)。

> **诚实口径声明**：本报告中的策略搜索对照与 Paper 压测均运行在确定性合成多行情周期样本（`synthetic_fixture`）与注入故障追踪上，用于验证**工程正确性、故障定位精度、防过拟合边界与性能加速**，**不构成实盘盈利证明**。

---

## 1. 回放差异诊断留出集评测（对应规划第 16 节）

共 **70 条留出追踪**：5 类可标注内部故障（重复成交、暂态 OMS 状态回退、扣费币种错误、双倍扣费、撤单冻结未释放）× 10 场景 = 50 条异常 + 20 条对照（8 正常一致、6 外部成交价差异、6 录制不完整）。

| 指标 | 实测结果 | 第 16 节验收门槛 | 结论 |
|---|---:|---:|---|
| 仅比较终态检出率（`end_state_detection_rate`） | **80.0%**（40/50） | 参照基线（漏掉全部 10 例暂态回退） | 证明终态比对存在结构性漏检 |
| 逐事件+阶段联合命中率（`event_stage_joint_hit_rate`） | **100.0%**（50/50） | ≥ 90.0% | **通过** |
| 对照组误报内部错误率（`control_false_positive_rate`） | **0.0%**（0/20） | ≤ 5.0% | **通过** |
| 缩减回归包离线重放通过率（`regression_pack_replay_rate`） | **100.0%**（50/50） | 100.0% | **通过** |

### Delta Debugging 与前缀检查点缓存消融（每类取前 2 例汇总）

| 缩减策略 | 候选尝试次数 | 跳过非法前置候选 | 实际重放事件总数 | 缓存命中 | 与全量重放输出一致 |
|---|---:|---:|---:|---:|---|
| 通用逐块删除（无依赖检查） | 226 | 0 | 822 | 0 | 是 |
| 依赖感知缩减（`dependency_aware`） | **138**（**-38.9%**） | 88 | 822 | 0 | 是 |
| 依赖感知 + 前缀检查点缓存（`CheckpointCache`） | **138** | 88 | **452**（**-45.01%**） | 108 | **100% 完全一致** |

---

## 2. 故障归因消融实验（对应规划第 05 节实验 2）

10 个隐藏标签配对任务（6 个注入内部账务/OMS 故障 + 4 个正常或外部成交差异对照），比较开启 `diagnose_diff` 的 **Fault-Aware Agent** 与关闭诊断的对照组：

| 实验组 | 故障隔离率 | 对照组误停率 | 故障下错误改策略次数 | 消耗模型调用数 |
|---|---:|---:|---:|---:|
| **Fault-Aware Agent（完整版）** | **100.0%**（6/6） | **0.0%**（0/4） | **0** | **42**（节省 47.5%） |
| No-Diagnostics Control（移除诊断） | 0.0%（0/6） | 0.0%（0/4） | 48 | 80 |

---

## 3. 策略搜索对照实验（对应规划第 05 节实验 1，合成 15m 样本）

10 个冻结研究任务 × 3 种子，统一算子白名单、AlphaAgent AST 复杂度上限、10 bps 手续费 + 5 bps 滑点与一次性封存评估锁（0 次封存泄露）：

| 对照组 | 运行次数 | 合法候选率 | 平均不同规则数 | 合成封存期均值净收益（bps） | 合成封存期最大回撤（bps） |
|---|---:|---:|---:|---:|---:|
| Fixed SMA 5/20 Baseline | 10 | 1.00 | 1.0 | 0.00 | 0.00 |
| Random DSL Search | 30 | 1.00 | 4.0 | 606.87 | 1.53 |
| One-Shot Proposal | 30 | 1.00 | 1.0 | 700.27 | 2.00 |
| Iterative Agent | 30 | 1.00 | 4.0 | 700.27 | 2.00 |

---

## 4. Paper 24 小时稳定性与 3 次主动断线演练（对应规划第 14 节）

- 运行长度：**1,440 根 1 分钟 K 线（24 小时）**
- 主动断线与重叠补缺恢复：**3/3 次全部恢复**，补入 `9` 根历史 K 线（仅重建指标状态，未补发过时单）
- 订单 / 成交：`9` 笔委托、`4` 笔成交、`0` 次风控拒单
- 账务不变量破坏：**0**（`ledger_state_hash`: `b1e1cd7ba4268a5afe58baf38e5be08292fc4d2c2e870566b3d11fedbe6cb6ff`）
- 诊断轨迹完整度：`complete = true`（27 条业务事件）

---

## 一键复现命令

```bash
uv run okxq benchmark --missions 10 --seeds 3
uv run okxq paper-soak
uv run okxq diff configs/sample_transient_trace.json
uv run okxq reduce configs/sample_transient_trace.json --output runtime/pack.json --preserve-end-equal
uv run okxq replay-case runtime/pack.json
```
