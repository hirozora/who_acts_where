"""Tables, interval plots, and deterministic cases for the football window study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inference import KEY


def data_table(root):
    entries=[]
    countries={"wys":["eng","fra","ger","ita","esp"],"sb":["eng","fra","ita","esp"]}
    for provider,leagues in countries.items():
        for league in leagues:
            prefix="wy" if provider=="wys" else "sb"
            file=root/"manifests"/f"{prefix}_{league}.json"
            fixtures=pd.read_json(file)
            for split,g in fixtures.groupby("split"):
                entries.append(dict(source=provider,league=league,split=split,fixtures=len(g),
                                    first_date=str(g.date.min())[:10],last_date=str(g.date.max())[:10]))
    return pd.DataFrame(entries)


def case_windows(folder,source):
    fields=[*KEY,"date","model","events","joint","attack_hits","attack_events"]
    rows=pd.read_parquet(folder/source/"core_windows.parquet",columns=fields)
    keys=[*KEY,"date"]
    def select(m):
        return rows[rows.model==m].set_index(keys).sort_index()
    m5,m1=select("M5"),select("M1")
    pd.testing.assert_index_equal(m5.index,m1.index)
    out=m5[["events","attack_events","attack_hits"]].copy()
    out["prior_attack_hits"]=m1.attack_hits
    out["new_nll"]=m5.joint/out.events
    out["prior_nll"]=m1.joint/out.events
    out["gain"]=out.prior_nll-out.new_nll
    out=out.reset_index()
    cases=[]
    # First five scored fixtures in each league. Within each fixture preserve both extremes.
    for league,g in out.groupby("league"):
        starts=g[["date","match_id"]].drop_duplicates().sort_values(["date","match_id"]).head(5)
        for r in starts.itertuples():
            game=g[(g.match_id==r.match_id)&(g.events>0)].sort_values(["gain","team_id","cut"],kind="stable")
            if len(game):
                cases.extend([game.iloc[[0]].assign(choice="lowest gain"),game.iloc[[-1]].assign(choice="highest gain")])
    return pd.concat(cases).assign(source=source)


def figure1(table,file):
    rows=table[(table.league=="equal") & (table.scope=="all")]
    fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    for ax,(source,label) in zip(axes,[("wys","Wyscout"),("sb","StatsBomb")]):
        pairs=[("D1","all","M5","M1","actor"),("D1","all","M5","M1","zone"),
               ("D3","named","noncausal_rest","M5","actor_nll"),("D3","named","noncausal_rest","M5","conditional_nll")]
        ticks=["Actor share","Zone given actor","Actor share","Zone given actor"]
        colors=["#007C75","#007C75","#9D5B25","#9D5B25"]
        for i,((exp_,stratum,model,reference,metric),y) in enumerate(zip(pairs,[3.4,2.4,1,0])):
            b=rows[(rows.source==source)&(rows.experiment==exp_)&(rows.stratum==stratum)
                   &(rows.model==model)&(rows.reference==reference)&(rows.metric==metric)]
            if len(b)!=1: raise ValueError((source,pairs[i],len(b)))
            r=b.iloc[0]
            ax.plot([r.lo95,r.hi95],[y,y],c=colors[i],lw=2)
            ax.scatter(r.gain,y,color=colors[i],s=41,zorder=3)
        ax.set_title(label); ax.axvline(0,color="#898989",ls=":",lw=1)
        ax.set_yticks([3.4,2.4,1,0],ticks)
        ax.set_ylim(-.55,4)
        ax.axhline(1.65,color=".82",lw=.8)
        ax.set_xlabel("NLL reduction (nats per action)")
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("In-match gain (top) and extra gain using the rest of the match (bottom)",fontsize=12)
    fig.savefig(file,dpi=180)
    plt.close(fig)


def figure2(table,file):
    r=table[(table.league=="equal")&(table.scope=="all")&(table.experiment=="D4")]
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for k,src in enumerate(["wys","sb"]):
        for j,cut in enumerate((30,75)):
            ax=axes[k,j]
            for metric,color,label,style in [("lateral_nll","#007C75","Left / centre / right","o"),
                                             ("depth_given_lane_nll","#9D5B25","Depth within lane","s")]:
                rows=[]
                for length in (2,5,10,15,30):
                    b=r[(r.source==src)&(r.metric==metric)&(r.stratum==f"cut{cut}_prefix{length}_all")]
                    if len(b)!=1: raise ValueError((src,cut,length,metric,len(b)))
                    rows.append(b.iloc[0])
                pts=pd.DataFrame(rows)
                xx=[2,5,10,15,30]
                ax.plot(xx,pts.gain,color=color,marker=style,label=label)
                ax.fill_between(xx,pts.lo95.to_numpy(float),pts.hi95.to_numpy(float),color=color,alpha=.13)
            ax.set_title(f"{'Wyscout' if src=='wys' else 'StatsBomb'} · minute {cut}")
            ax.set_xticks([2,5,10,15,30])
            ax.axhline(0,color=".6",ls=":",lw=1)
            if j==0: ax.set_ylabel("NLL reduction (nats/action)")
            if k==1: ax.set_xlabel("Visible history (minutes)")
            if k==0 and j==1: ax.legend(fontsize=8,frameon=False)
            ax.spines[["right","top"]].set_visible(False)
    fig.savefig(file,dpi=180)
    plt.close(fig)


def transition_cases(root,folder,dest):
    records=[]
    for src in ("wys","sb"):
        p=folder/src
        match_dates=pd.read_parquet(p/"core_windows.parquet",columns=["league","match_id","date"]).drop_duplicates()
        subs=pd.read_csv(p/"substitution_cases.csv").merge(match_dates,on=["league","match_id"],validate="many_to_one")
        sub=subs.query("role_group=='same' and band=='primary' and events>0").sort_values(
            ["date","match_id","minute","team_id","entrant"]).head(1)
        for x in sub.itertuples():
            records.append(dict(source=src,case="substitute",league=x.league,date=x.date,match_id=x.match_id,
                team_id=x.team_id,player_id=x.entrant,minute=x.minute,events=x.events,reference_nll=x.self_nll/x.events,
                model_nll=x.selected_nll/x.events,description=f"outgoing prefix events={x.donor_observations}"))
        if src=="sb":
            d=json.loads((root/"models/sb_transitions.json").read_text())["discount"]
            ss=pd.read_csv(p/"tactical_shift_cases.csv").merge(match_dates,on=["league","match_id"],validate="many_to_one")
            ss=ss[ss.events>0].sort_values(["date","match_id","match_second","team_id","player_id"]).head(1)
            for _,x in ss.iterrows():
                records.append(dict(source=src,case="announced_shift",league=x.league,date=x.date,match_id=x.match_id,
                    team_id=x.team_id,player_id=x.player_id,minute=x.match_second/60,events=x.events,
                    reference_nll=x.nll_discount_1/x.events,model_nll=x[f"nll_discount_{d:g}"]/x.events,
                    description=f"role {x.old_position} to {x.new_position}; discount={d:g}"))
    pd.DataFrame(records).to_csv(dest/"transition_cases.csv",index=False)


def figure_cases(root,folder,dest,cases):
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout="constrained")
    for i,src in enumerate(("wys","sb")):
        by_source=cases[cases.source==src]
        earliest=by_source.sort_values(["date","match_id","league"]).iloc[0]
        selected=by_source[(by_source.league==earliest.league)&(by_source.match_id==earliest.match_id)]
        ids=earliest.league
        data_path=root/"data"/(("wy" if src=="wys" else "sb")+"_"+ids)/"panel.npz"
        with np.load(data_path,allow_pickle=False) as data, np.load(folder/src/f"core_probs_{ids}.npz",allow_pickle=False) as forecast:
            idx=forecast["index"]
            for j,(_,w) in enumerate(selected.iterrows()):
                locations=(data["match_id"][idx]==w.match_id)&(data["team_id"][idx]==w.team_id)&(data["minute"][idx]==w.cut)
                if locations.sum()!=1: raise ValueError("Missing or multiple forecast snapshots for regular case")
                row=int(np.flatnonzero(locations)[0]); target=int(idx[row])
                ids_here=data["players"][target]; counts=data["y"][target]
                m1,m5=forecast["M1"][row],forecast["M5"][row]
                b=np.where(ids_here[:,None]>0,m5,-1)
                slots,zones=np.unravel_index(np.argsort(-b.ravel(),kind="stable")[:5],b.shape)
                xx=np.arange(5)
                ax=axes[i,j]
                ax.bar(xx-.24,m1[slots,zones],width=.23,label="Pre-match",color="#9A9EA4")
                ax.bar(xx,m5[slots,zones],width=.23,label="In-match",color="#007C75")
                ax.bar(xx+.24,counts[slots,zones]/w.events,width=.23,label="Observed",color="#9D5B25")
                ax.set_xticks(xx,[f"{pid} / {z}" for pid,z in zip(ids_here[slots],zones)],fontsize=8)
                ax.set_title(f"{src.upper()}, fixture {int(w.match_id)}, minute {int(w.cut)} · {w.choice}",fontsize=10)
                if j==0: ax.set_ylabel("Fraction of team actions")
                if i==1: ax.set_xlabel("Named player ID / origin zone")
                if i==0 and j==0: ax.legend(fontsize=8,frameon=False)
                ax.spines[["right","top"]].set_visible(False)
    fig.savefig(dest/"case_forecast.png",dpi=160)
    plt.close(fig)


def format_stats(rows):
    return rows[["source","experiment","stratum","model","reference","metric","matches","n",
                 "reference_value","model_value","gain","lo95","hi95"]]


def main(root,stage):
    folder=root/"results"/stage
    base=folder/"statistics"
    dest=folder/"report"
    dest.mkdir(exist_ok=True,parents=True)
    allstats=pd.concat([pd.read_csv(base/f"{src}_contrasts.csv").assign(source=src)
                        for src in ["wys","sb"]],ignore_index=True)
    equal=allstats.query("league=='equal' and scope=='all'").rename(columns={"scored_fixtures":"matches","denominator":"n"})
    tab1=data_table(root)
    tab1.to_csv(dest/"table1_data.csv",index=False)
    tables={
        2:equal[equal.experiment.isin(["D1","D2"]) & equal.stratum.isin(["all","early","late"])],
        3:equal[equal.experiment.isin(["D5","D5a","D5b"])],
        4:equal[equal.experiment=='D6'],
        5:equal[equal.experiment=='D8'],
    }
    for number,part in tables.items():
        if part.empty: raise ValueError(f"Table {number} has no results")
        format_stats(part).to_csv(dest/f"table{number}.csv",index=False)
    downstream=pd.concat([pd.read_csv(folder/s/"downstream_metrics.csv").assign(source=s) for s in ("wys","sb")])
    downstream.to_csv(dest/"table6.csv",index=False)
    wc=pd.read_json(root/"results/wc2018/wc_summary.json")
    wc.to_csv(dest/"table6_worldcup.csv",index=False)
    format_stats(equal[~equal.experiment.isin(["D1","D2","D5","D5a","D5b","D6","D8"])]).to_csv(
        dest/"secondary.csv",index=False)
    h=pd.concat([pd.read_csv(base/f"{src}_hypotheses.csv").assign(source=src) for src in ["wys","sb"]])
    h.to_csv(dest/"hypotheses.csv",index=False)
    shared=h.pivot(index="hypothesis",columns="source",values="passes")
    shared["applies_to"]=np.where(shared.index=="H3","StatsBomb","both providers")
    shared["passes_required_providers"]=[bool(x.sb) if key=="H3" else bool(x.sb and x.wys) for key,x in shared.iterrows()]
    shared.to_csv(dest/"cross_source_decisions.csv")
    sensitivity=allstats[(allstats.scope!="all") & (allstats.league=="equal")]
    sensitivity.to_csv(dest/"exposure_sensitivity.csv",index=False)
    cases=pd.concat([case_windows(folder,s) for s in ("wys","sb")],ignore_index=True)
    cases.to_csv(dest/"regular_cases.csv",index=False)
    transition_cases(root,folder,dest)
    figure_cases(root,folder,dest,cases)
    figure1(allstats,dest/"fig1_actor_vs_zone.png")
    figure2(allstats,dest/"fig2_prefix_by_axis.png")
    overview=["# 赛中有球区域预测实验结果", "",
        "各国先将差值分子除以相应分母，再给纳入的国家相同权重。有明确优劣方向的比较中，正值表示模型一栏更好。覆盖率与校准偏差报告变化方向，需参照标称概率解读。区间按比赛为簇、在每个联赛内配对重抽 5,000 次。表中模型使用本次实验拟合的参数。",
        "", "## 假设检验", "",
        ("以下开发结果用于检查推断流程与冻结阈值。" if stage=="dev" else
         "下列比较在各数据商内使用 Holm 校正。H1b 检验执行者信息增益是否处于上界以内。H4 同时检验 M5 对 M6 和 M7 的等效性。"),
         "", "| 数据商 | 假设 | 效应 | 区间 | 校正 p | 通过预定规则 |","|---|---|---:|---|---:|---|"]
    for row in h.itertuples():
        if row.hypothesis=="H4":
            effect="M6 与 M7"; interval=row.reason.replace("; "," / ")
        else:
            effect=f"{row.gain:.5f}"
            low,high=(row.lo90,row.hi90) if row.hypothesis=="H1b" else (row.lo95,row.hi95)
            interval=f"[{low:.5f}, {high:.5f}]"
        overview.append(f"| {row.source} | {row.hypothesis} | {effect} | {interval} | {row.holm_p:.4f} | {'是' if row.passes else '否'} |")
    cross=shared[(shared.applies_to=="both providers") & shared.passes_required_providers].index
    overview.extend(["",("开发期两地均达到效应和校正规则的项目为 " if stage=="dev" else "两家数据源均达到效应和校正规则的假设为 ")+(", ".join(cross) if len(cross) else "零项")+"。H3 单列于 StatsBomb。其余假设及其方向与不确定性见[两源合判](cross_source_decisions.csv)。",
        "", "## 图表与逐项依据", "",
        "[数据与划分](table1_data.csv) · [主比较与同边际配对](table2.csv) · [阵容位置](table3.csv) · [替补](table4.csv) · [变阵](table5.csv) · [下游任务](table6.csv)。",
        "", "![执行者与区域预测的改善](fig1_actor_vs_zone.png)",
        "", "上方两行用所有目标动作评估实时预测。下方两行仅用具名球员，额外读取目标窗以外的本场记录来回顾性估计尚有多少可利用的信号。两个部分的分母不同。",
        "", "![横向与纵深的预测改善](fig2_prefix_by_axis.png)",
        "", "曲线使用同一批 30、75 分钟截点，填色为逐点 95% 区间。",
        "", "[规则抽样的球队窗口案例](regular_cases.csv)对每个联赛按日期取最早五场比赛，每场分别保留增益最高和最低的窗口。个案只展示预测差异。另列按时间取到的[首个合格替补和变阵](transition_cases.csv)，以及[真实动作与预报的五格对比](case_forecast.png)。",
        "", "[逐项推断](hypotheses.csv) · [与既往评分重叠及时间顺序敏感性](exposure_sensitivity.csv) · [次要与探索性结果](secondary.csv) · [Wyscout 逐国与重叠敏感性](../statistics/wys_contrasts.csv) · [StatsBomb 逐国与重叠敏感性](../statistics/sb_contrasts.csv)。",
        "", "模型与参照的绝对分数对应同一批合资格目标。表内全场五格的分母为全部动作，进攻三区五格的分母为进攻三区动作。世界杯另列两家事件来源的[同事件执行者分歧](table6_worldcup.csv)。主要联合 NLL 包含 OTHER；按窗等权的 NLL 只给有动作的窗口计分。"])
    checks=[
        ("I0.1","比赛名单及划分","table1_data.csv"),("I0.2","上半场逐位比对","../../I02_legacy_parity.json"),
        ("I0.3","供应商字段与时间顺序","../../data_audit.json"),("I0.4","窗口与模型数值核验","../../I04_wys.json"),
        ("I0.5","冻结协议","../../../PROTOCOL.md"),("D1","模型与两个 NLL 分量","table2.csv"),
        ("D2","双边际","table2.csv"),("D3","上限与分解","fig1_actor_vs_zone.png"),
        ("D4","可见前缀长度","fig2_prefix_by_axis.png"),("D5","阵容位置","table3.csv"),
        ("D6","替补及替换边","table4.csv"),("D7","开球及红牌","secondary.csv"),
        ("D8","已宣布战术换位","table5.csv"),("D9","同钟换人队友对照","secondary.csv"),
        ("D10","整窗计数与区间","secondary.csv"),("D11","执行者识别与模拟质检","table6.csv"),
        ("D11c","世界杯来源分歧","table6_worldcup.csv"),("D12","时延、角色等敏感性","secondary.csv"),
        ("D13","队友、近期及射门对照","secondary.csv"),("S5","概率档校准","secondary.csv"),
        ("A1","常规、替补与变阵案例","regular_cases.csv"),("A2-wys","CPU耗时","../../A2_wys.json"),
        ("A2-sb","CPU耗时","../../A2_sb.json")]
    if stage=="confirm":
        checks.extend([("C1","Wyscout 确认","../statistics/wys_hypotheses.csv"),
                       ("C2","StatsBomb 确认","../statistics/sb_hypotheses.csv"),
                       ("C3","各国与跨国分层及异质性","../statistics/wys_contrasts.csv")])
    for step,title,path in checks:
        if not (dest/path).is_file(): raise FileNotFoundError((step,path))
    pd.DataFrame(checks,columns=["step","deliverable","file"]).to_csv(dest/"checklist.csv",index=False)
    runtime=[json.loads((root/f"results/A2_{s}.json").read_text())["milliseconds"] for s in ("wys","sb")]
    overview.extend(["","[实验交付清单](checklist.csv)。使用开发期 CPU 基准各 1,000 次测量，"
        +f"Wyscout 的 p50/p95 为 {runtime[0]['p50']:.3f}/{runtime[0]['p95']:.3f} ms，"
        +f"StatsBomb 为 {runtime[1]['p50']:.3f}/{runtime[1]['p95']:.3f} ms。读取预构建窗口后计算，"
        +"事件供应商的传输延迟另按 2 秒假设。"])
    (dest/"RESULTS.md").write_text("\n".join(overview)+"\n")
    print(dest/"RESULTS.md",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",choices=["dev","confirm"],required=True)
    a=p.parse_args()
    main(a.root.resolve(),a.stage)
