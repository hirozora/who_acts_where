# 今天谁在哪里处理球：赛中球员有球区域预测

2026-12-02 整理。本文件夹集中存放这条路线的正式研究、冻结模型、论文草稿和历史材料，全部从原位置复制而来，原目录 `/home/li/football/onball_participation/ads_research_review` 没有改动。

## 研究问题

在比赛第 15、30、60、75 分钟，只用已经交付的事件数据，预测每支球队接下来 15 分钟的有球动作会由哪些在场球员、从九个区域中的哪一个发起，即“球员 × 区域”的联合分布。主指标是每次动作的联合负对数似然（NLL，越低越好），它可以精确分解为“谁”（执行者份额）和“在哪里”（给定执行者的区域）两项。

## 现状

- **正式研究 `study/` 已完成开发、冻结和确认。** 确认集为 Wyscout 2017/18 五个联赛 1,091 场、StatsBomb 2015/16 四个联赛 1,127 场。冻结代码为提交 `b0a3e8b`，确认阶段 0 个失败任务。
- **论文草稿 `paper/` 写于正式研究之前。** 它依据的是更早的过夜确认（`archive/04_overnight_confirmation`），口径和结论与正式研究不同，需要重写（见“需要处理的问题”第 1、5 条）。

## 确认结果

各项为 M5（19 系数逐通道门控）相对赛前个人档案（M1）的 NLL 改善，单位为 nats/动作，按整场重抽 5,000 次，联赛等权。

| 预注册假设 | Wyscout | StatsBomb |
|---|---|---|
| H1a 赛中证据改善“在哪里” | ✓ +0.080 [0.077, 0.083] | ✓ +0.071 [0.068, 0.074] |
| H1b “多少”在赛前基本确定（90% 上界 < 0.01） | ✓ +0.0032 | ✓ +0.0026 |
| H2 固定相同的球员、区域边际后仍有改善 | ✓ +0.067 [0.064, 0.070] | ✓ +0.063 [0.061, 0.066] |
| H3 首发细位置之外仍有改善（仅 StatsBomb） | — | ✓ +0.035 [0.032, 0.037] |
| H4 M5 与 M6、M7 都等效（±0.005） | ✗ M6 等效；M7 比 M5 差 0.011 | ✗ M6 等效；M7 比 M5 差 0.013 |
| H5 同位置替补继承被换下者的信息 | ✓ +0.030 [0.023, 0.038] | ✓ +0.019 [0.015, 0.025] |

其他主要结果（详见 [FINDINGS.md](study/results/confirm/report/FINDINGS.md)）：
- 约 96% 的联合收益来自区域项；进攻三区五项清单覆盖率 42.2% → 45.4%（Wyscout）、40.9% → 43.9%（StatsBomb）。
- 横向通道最早可辨：只看前 2 分钟，横向 NLL 已改善约 0.03；纵深在已知横带后只改善 0.004–0.007。
- M5 比固定双强度规则 M4 好 0.018 / 0.025，比生成滚动 M8 好 0.013 / 0.015。
- 剔除过夜确认评过分或校准过的场次后（843 场 / 788 场），区域增益仍为 0.080 / 0.071。
- 变阵公告之后清空旧的本场计数，区域 NLL 改善 0.129（StatsBomb）。
- 执行者归属质检：人为把 5% 事件的执行者换成同位置队友，标记最可疑的 1% 事件时，其中确为注入错误的比例从 0.40 升到 0.53（Wyscout）。
- 负结果：稳态下的队友信息、近期加权、射门下游预测都没有收益。

## 需要处理的问题

1. **“首发位置之外仍有信息”在两次确认中结论不一致。**
   - 正式研究的细位置先验比不用位置的个人档案还差 0.007，是偏弱的对照；H3 的 +0.035 是相对它得到的，并汇总了四个时点：15、30 分钟为 +0.019、+0.025，60、75 分钟为 +0.043、+0.054。下半场的细位置仍是首发位置，没有吸收变阵。
   - 过夜确认只比较上半场、只计传球，赛前参照是“这名球员在这个位置通常怎么分布”，细位置包含截至当时已公布的变阵。在 StatsBomb 英法上，赛中更新只剩 0.0057，清单覆盖几乎不变。
   - 写论文前，应在正式研究的数据上补做与过夜确认同类的强名单基线。这是探索性分析，不改变已冻结的结论。
2. **H4 未通过的方向是紧凑模型更好。** 写作时要说明 M7 只在 4 个训练轮数中选型，调参预算有限。
3. **变阵结果（+0.129）假设 StatsBomb 的变阵标签能实时送达**，这一点没有验证。
4. **确认集与过夜确认有重叠。** Wyscout 意西 248 场、StatsBomb 英法 299 场此前已被评分，另有 StatsBomb 40 场此前用于校准；正式研究按协议报告了剔除这些场次的结果，结论不变。论文中应如实披露。
5. **论文草稿需按正式研究重写。** 草稿只计传球，数据为过夜确认的 692 场，标题和摘要采用“价值取决于名单揭示了多少”的有条件表述。

## 目录

| 路径 | 内容 |
|---|---|
| [study/](study/) | 正式研究。代码受 git 管理（冻结提交 `b0a3e8b`，封存提交 `5808407`，之后是未提交的搬迁改动，见 [RELOCATION.md](study/RELOCATION.md)） |
| [study/PROTOCOL.md](study/PROTOCOL.md) | 冻结协议：假设、判定规则、选型网格、统计方法、修订记录 |
| [study/results/confirm/report/](study/results/confirm/report/) | 确认报告：[FINDINGS.md](study/results/confirm/report/FINDINGS.md)（中文要点）、[RESULTS.md](study/results/confirm/report/RESULTS.md)、六张主表、两张图、案例、[交付清单](study/results/confirm/report/checklist.csv) |
| [study/results/dev/report/](study/results/dev/report/) | 开发期报告 |
| [study/models/](study/models/) | 冻结模型（见下表） |
| [study/manifests/](study/manifests/) | 九个“数据商 × 联赛”的比赛清单与划分 |
| study/data/、study/raw/ | 处理后的输入面板；StatsBomb 原始缓存（四个联赛） |
| [paper/](paper/) | 论文草稿（LaTeX 与 PDF），基于过夜确认 |
| [tools/forecast.py](tools/forecast.py) | 用冻结模型查看任一球队窗口的预测 |
| [archive/](archive/) | 路线上的历史材料，见 [archive/README.md](archive/README.md) |

## 模型

| 文件 | 内容 |
|---|---|
| `study/models/core_wys.json`、`core_sb.json` | M0–M6 的拟合：执行者份额强度、M3 单一强度、M4 横纵强度、**M5 主模型**（`gate`，19 个系数）、M6 小网络（`mlp`，179 个参数） |
| `study/models/wys/sequence.pt`、`sb/sequence.pt` | M7：球员感知 Transformer 窗口模型；同目录 `sequence.json` 含选型记录和 M8 生成滚动的参数 |
| `study/models/wys_transitions.json`、`sb_transitions.json` | 替补模型 R1、R2、R3（选定 R1）与变阵后的证据折扣 |
| `study/models/diagnostics_wys.json`、`diagnostics_sb.json` | 名单代理、非因果参照、队友修正和计数模型的参数 |

两家数据商各自在本家的英超开发期拟合，冻结后不经改动用于该数据商的所有确认联赛。

## 使用模型

在本文件夹运行：

```bash
python3 tools/forecast.py --source wy --league ita --list 10
python3 tools/forecast.py --source wy --league ita --match 2576031 --team 3197 --minute 60
python3 tools/forecast.py --source sb --league eng --match 3754036 --team 41 --minute 15 --models M1 M5 --csv out.csv
```

输出每名在场球员的预测份额、实际动作数、左中右与本方 / 中场 / 前场的分布，以及进攻三区的五项清单和实际发生的次数；`--csv` 另存完整的球员 × 九区表。工具直接调用 `study/core.py` 的 `predict()`，与确认结果逐格一致。

## 复现

完整流程见 [study/README.md](study/README.md)，在 `study/` 中运行。外部输入只有一个：Wyscout 公开数据所在的 `/home/li/football/scene_regularity_release`。StatsBomb 原始数据已在 `study/raw/`，也可以用 `sb_download.py` 和 `fetch_leagues.py` 从固定版本重新下载。M7 训练需要 GPU。

快速核对：

```bash
cd study
python -m pytest -q
python audit_scores.py confirm wys --out /tmp/recomputed_wys.json
```

2026-12-02 已在新位置验证：16 项测试通过；从原始数据重建 Wyscout 英超、StatsBomb 英超的全部 21 个输入文件，与原研究逐字节一致；确认阶段的分数复算与存档完全相同。

## 数据与许可

- **Wyscout**：Pappalardo 等发布的 2017/18 公开数据（Figshare，CC BY 4.0），发表时署名作者与数据商。
- **StatsBomb**：开放数据仓库，固定版本 `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`。仅限研究与分析，不得再分发原始数据或商用，发表分析时须标注 StatsBomb 并使用其标志。因此 `study/raw/` 不能随代码公开。
- **Transfermarkt** 位置数据没有使用：其条款禁止用于机器学习。

## 与原位置的对应

| 本文件夹 | 原位置（未改动） |
|---|---|
| `study/` | `ads_research_review/claude_assessment/full_study/`，另并入 `overnight_confirmation/data/sb_raw/` 的英法缓存和 `sb_download.py` |
| `paper/` | `ads_research_review/paper_draft/` |
| `archive/01_original_plan/` | `ads_research_review/` 顶层文件与 `method_study/` |
| `archive/02_assessment/` | `ads_research_review/claude_assessment/`（不含 `full_study/`） |
| `archive/03_substitution_transfer/` | `ads_research_review/substitution_transfer/` |
| `archive/04_overnight_confirmation/` | `ads_research_review/overnight_confirmation/` |
