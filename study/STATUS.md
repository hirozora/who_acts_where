# 有球分工预测实验状态

更新时间为北京时间 2026-12-02 10:30。

| 阶段 | 完成情况 |
|---|---|
| 比赛清单 | 9/9 |
| 两家数据商主面板 | 9/9 |
| 上半场逐位复现记录 | 已生成 |
| 开发 wys | M0–M6 与 IPF、M7–M8、替补与变阵、执行者质检、概率校准，诊断已输出 3 个联赛 |
| 开发 sb | M0–M6 与 IPF、M7–M8、替补与变阵、执行者质检、概率校准，诊断已输出 1 个联赛 |
| 确认 wys | M0–M6 与 IPF、M7–M8、替补与变阵、执行者质检、概率校准，诊断已输出 5 个联赛 |
| 确认 sb | M0–M6 与 IPF、M7–M8、替补与变阵、执行者质检、概率校准，诊断已输出 4 个联赛 |
| 确认协议 | 已冻结 |

## 后台运行记录

- 2026-12-02T02:27:43+00:00　diagnostics_sb_fra　completed
- 2026-12-02T02:28:26+00:00　diagnostics_sb_ita　completed
- 2026-12-02T02:28:57+00:00　diagnostics_sb_esp　completed
- 2026-12-02T02:28:58+00:00　inference　running
- 2026-12-02T02:29:56+00:00　inference　completed
- 2026-12-02T02:29:57+00:00　score_audit_sb　running
- 2026-12-02T02:29:57+00:00　score_audit_wys　running
- 2026-12-02T02:30:02+00:00　score_audit_wys　completed
- 2026-12-02T02:30:03+00:00　score_audit_sb　completed
- 2026-12-02T02:30:04+00:00　report　running
- 2026-12-02T02:30:08+00:00　report　completed
- 2026-12-02T02:30:09+00:00　confirmation　completed

[dev 结果报告](results/dev/report/RESULTS.md)

[confirm 结果报告](results/confirm/report/RESULTS.md)

完整的确认步骤和退出码见 [运行日志](logs/)。
