"""Position/role matchup effects, out-of-sample lineup choice and mechanisms.

Use frozen pregame candidates and feature panel from fantasy_matchup_research.
Join realized stats solely as outcomes. Role boundaries set in code, no outcome
based subgroup search. Compare models with identical samples per target.
"""
from __future__ import annotations
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from fantasy_matchup_research import prepare,predict,HIST,OWN,DEF,TACT,STATS,KEY
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def role_group(x):
    pos=x.position
    return np.select([pos.eq("TE")&x.targets_3.ge(6),pos.eq("TE"),
        pos.eq("WR")&x.targets_3.ge(8),pos.eq("WR"),
        pos.eq("RB")&x.targets_3.ge(4),pos.eq("RB")&x.carries_3.ge(15),pos.eq("RB"),
        pos.eq("QB")&x.carries_3.ge(5),pos.eq("QB")],
        ["TE_high_target","TE_lower_target","WR_high_target","WR_lower_target","RB_receiving","RB_high_carry","RB_other","QB_mobile","QB_other"],default="unknown")

def attach(x,p):
    k=KEY+["player_id"]
    q=p[k+STATS].rename(columns={c:"real_"+c for c in STATS})
    z=x.merge(q,on=k,how="left",validate="one_to_one",indicator=True)
    if not z.recorded.eq(z._merge.eq("both")).all():raise ValueError("Recorded population changed")
    for c in STATS:
        col="real_"+c
        if z.loc[z.recorded,col].isna().any():raise ValueError("Missing observed target")
        z[col]=z[col].fillna(0.)
    if not np.allclose(z.actual,z.real_fantasy_points_ppr):raise ValueError("PPR target mismatch")
    z["role"]=role_group(z)
    # Non-TD receiving/rushing production separates touches/yardage from TD
    # and turnover effects without using realized efficiency as a predictor.
    z["real_non_td_skill_ppr"]=z.real_receptions+.1*(z.real_receiving_yards+z.real_rushing_yards)
    z["real_non_td_qb_yards"]=.04*z.real_passing_yards+.1*z.real_rushing_yards
    return z.drop(columns="_merge")

def evaluate(x):
    usage=[k for k in HIST if k.startswith(("targets_","carries_","attempts_"))]
    player=HIST
    env=["home"]+player+OWN
    rows=[]
    for pos,g in x.groupby("position"):
        g=g.copy()
        dvp=["raw_dvp","adjusted_dvp"]
        all_def=DEF+TACT+dvp
        roles=sorted(g.role.unique())
        interaction=[]
        for role in roles:
            for d in dvp:
                key=role+"_"+d
                # Centering handled by training-only scaling in ridge;
                # shrink by including the role and matchup main effects.
                g[key]=g[d]*g.role.eq(role).astype(float)
                interaction.append(key)
            g["role_"+role]=g.role.eq(role).astype(float)
        flags=["role_"+r for r in roles]
        base=(usage if pos=="TE" else env)+flags
        variants={"base":base,"dvp":base+dvp,"defense":base+all_def,"role_interactions":base+all_def+interaction}
        targets=["actual","real_targets","real_carries","real_receptions","real_receiving_yards","real_rushing_yards"]
        if pos=="QB":targets=["actual","real_attempts","real_carries","real_passing_yards","real_non_td_qb_yards"]
        else:targets+=["real_non_td_skill_ppr"]
        for target in targets:
            for year in (2024,2025,2026):
                tr=g.loc[g.season.lt(year)].copy();te=g.loc[g.season.eq(year)].copy()
                if len(tr)<100 or len(te)<50:continue
                tr["actual"]=tr[target];truth=te[target].to_numpy(float)
                for name,cols in variants.items():
                    z=te[KEY+["season","week","player_id","position","role","recorded","raw_dvp","adjusted_dvp"]].copy()
                    z["target"]=target;z["actual"]=truth;z["variant"]=name;z["pred"]=predict(tr,te,cols);rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summary(x):
    rng=np.random.default_rng(42);out=[]
    for (year,pos,target),g in x.groupby(["season","position","target"]):
        for role,v in [("all",g)]+list(g.groupby("role")):
            p=v.pivot(index=KEY+["player_id"],columns="variant",values="pred")
            a=v.loc[v.variant.eq("base")].set_index(KEY+["player_id"]).actual.reindex(p.index)
            if p.isna().any().any():raise ValueError("Unmatched rows")
            for name in p:
                d=(abs(p[name]-a)-abs(p.base-a)).groupby(level="game_id").agg(["sum","count"])
                ix=rng.integers(len(d),size=(1000,len(d)));boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                out.append(dict(season=int(year),position=pos,target=target,role=role,variant=name,n=len(a),mae=float(abs(p[name]-a).mean()),base_mae=float(abs(p.base-a).mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return out

def pairwise(x):
    # Compare close start/sit choices across different teams in the same week.
    # Candidate pairs chosen on BASE forecast, never realized points.
    # Pair errors share players and games: report week-cluster uncertainty.
    rows=[];rng=np.random.default_rng(42)
    g=x.loc[x.target.eq("actual")]
    for (year,pos),v in g.groupby(["season","position"]):
        p=v.pivot(index=["week","game_id","team","player_id"],columns="variant",values="pred").reset_index()
        a=v.loc[v.variant.eq("base"),["week","game_id","team","player_id","actual"]]
        p=p.merge(a,on=["week","game_id","team","player_id"],validate="one_to_one")
        cols=["base","dvp","defense","role_interactions"]
        outcomes=[]
        for week,t in p.groupby("week"):
            pred=t[cols].to_numpy();y=t.actual.to_numpy();team=t.team.to_numpy()
            i,j=np.triu_indices(len(t),1)
            ok=(team[i]!=team[j])&(abs(pred[i,0]-pred[j,0])<=2)&(y[i]!=y[j])
            i,j=i[ok],j[ok]
            if not len(i):continue
            correct=np.where(pred[i]>pred[j],(y[i]>y[j])[:,None],np.where(pred[i]<pred[j],(y[i]<y[j])[:,None],.5))
            selected=np.where(pred[i]>pred[j],y[i,None],np.where(pred[i]<pred[j],y[j,None],.5*(y[i,None]+y[j,None])))
            for n,name in enumerate(cols):
                outcomes.append(dict(week=week,variant=name,n=len(i),correct=float(correct[:,n].sum()),points=float(selected[:,n].sum()),delta_points=float((selected[:,n]-selected[:,0]).sum()),flips=int(((pred[i,n]-pred[j,n])*(pred[i,0]-pred[j,0])<0).sum())))
        q=pd.DataFrame(outcomes)
        if q.empty:continue
        for name,a in q.groupby("variant"):
            ix=rng.integers(len(a),size=(1000,len(a)));boot=a.delta_points.to_numpy()[ix].sum(axis=1)/a.n.to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),position=pos,variant=name,pairs=int(a.n.sum()),weeks=len(a),win_rate=float(a.correct.sum()/a.n.sum()),mean_selected_points=float(a.points.sum()/a.n.sum()),delta_points=float(a.delta_points.sum()/a.n.sum()),delta_points_95=np.quantile(boot,[.025,.975]).tolist(),flips=int(a.flips.sum())))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/fantasy_roles");out.mkdir(parents=True,exist_ok=True)
    fs=[]
    for y in range(2022,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        fs.append(prepare(nfl.load_player_stats([y],summary_level="week").to_pandas(),s))
    x=attach(pd.read_parquet("reports/fantasy_matchup/panel.parquet"),pd.concat(fs,ignore_index=True))
    v=evaluate(x);r=summary(v);pairs=pairwise(v)
    v.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"role_comparisons.csv",index=False);pd.DataFrame(pairs).to_csv(out/"pairwise.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"pairwise":pairs,"limitations":["Retrospective pregame workload roles and exploratory fixed thresholds; no true routes or active roster information. TE usage baseline chosen after previous research, not untouched validation.","Realized opportunity and non-TD yardage outcomes are separate targets, not causal mediation estimates. Full PPR scoring from source. Close pairs selected by base forecast within two points; cross-team pairwise results overlap heavily, week-bootstrap intervals limited.","Same candidate sample; absent player rows mean zero recorded team production, not verified inactive status. No independent prospective confirmation or production promotion."]},indent=2)+"\n")
    print("FANTASY_ROLE_RESULTS",json.dumps([q for q in r if q["season"] in (2025,2026) and q["target"]=="actual"]),flush=True)
    print("FANTASY_MECHANISMS",json.dumps([q for q in r if q["season"]==2026 and q["target"]!="actual" and q["role"]=="all"]),flush=True)
    print("FANTASY_PAIRWISE",json.dumps(pairs),flush=True)
if __name__=="__main__":main()
