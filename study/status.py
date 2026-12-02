"""Build the morning overview from completed files and the durable job journal."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent
SOURCES=('wys','sb')
PHASES={'wys':('eng','fra','ger','ita','esp'),'sb':('eng','fra','ita','esp')}

def summary():
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    lines=['# 有球分工预测实验状态','',f'更新时间为北京时间 {now}。','',
           '| 阶段 | 完成情况 |','|---|---|']
    lines.append(f"| 比赛清单 | {len(list((ROOT/'manifests').glob('*.json')))}/9 |")
    lines.append(f"| 两家数据商主面板 | {len(list((ROOT/'data').glob('*/panel.npz')))}/9 |")
    lines.append(f"| 上半场逐位复现记录 | {'已生成' if (ROOT/'results/I02_legacy_parity.json').exists() else '等待验收'} |")
    for stage,label in [('dev','开发'),('confirm','确认')]:
        for s in SOURCES:
            folder=ROOT/'results'/stage/s
            done=[title for title,fn in [('M0–M6 与 IPF','core_windows.parquet'),('M7–M8','sequence_windows.parquet'),
                ('替补与变阵','transitions_matches.csv'),('执行者质检','downstream_metrics.csv'),
                ('概率校准','calibration_matches.csv')] if (folder/fn).is_file()]
            n=len(list(folder.glob('*/diagnostics_matches.csv')))
            lines.append(f'| {label} {s} | '+('、'.join(done)+f'，诊断已输出 {n} 个联赛' if done else '等待上游')+' |')
    lines.append(f"| 确认协议 | {'已冻结' if (ROOT/'FROZEN.json').is_file() else '等待开发和审计完成'} |")
    journal=ROOT/'logs/run_journal.jsonl'
    if journal.exists():
        events=[json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
        lines.extend(['','## 后台运行记录',''])
        for e in events[-12:]: lines.append(f"- {e['time']}　{e['task']}　{e['status']}")
    for stage in ('dev','confirm'):
        folder=ROOT/'results'/stage/'report'
        if (folder/'RESULTS.md').exists():lines.extend(['',f'[{stage} 结果报告](results/{stage}/report/RESULTS.md)'])
    lines.extend(['','完整的确认步骤和退出码见 [运行日志](logs/)。'])
    path=ROOT/'STATUS.md'
    path.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    summary()
