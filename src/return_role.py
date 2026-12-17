"""Participation-aware workload correction; conditional on resuming a role.
No target actuals or inferred injury status enter the forecast. Retain team
budgets and unknown reserve. Test on prior-only 2025–26 returner cohorts.
"""
from pathlib import Path
import json,unittest
import numpy as np
import pandas as pd
from player_usage_research import prepare,MARKETS,OTHER
from team_play_policy_research import release_history
from chronology_audit import kickoff_utc
from live_player_exact import KEY,GROUP,efficiency,touchdowns,point_forecast,marginal_qb,distribution_prepare
from positional_efficiency import prepare as eff_prepare
from touchdown_research import prepare as td_prepare
from ppr_research import truth_panel

def role_profiles(h,team):
    a=h.loc[h.team.eq(team)]
    games=a.game_id.drop_duplicates().tolist()[-8:]
    a=a.loc[a.game_id.isin(games)]
    if len(games)<4:return {},{}
    totals=a.groupby("game_id")[MARKETS].sum().reindex(games)
    by={};absent={}
    for pid,g in a.groupby("player_id"):
        if pid.startswith("__"):continue
        z=g.set_index("game_id")[MARKETS].reindex(games).fillna(0)
        participation=z.sum(axis=1)>0
        # Proxy for offensive participation, not a medical label. A game
        # with zero opportunities in one market can still be a played game.
        if participation.iloc[-1] or participation.sum()<3:continue
        last=z.loc[participation].tail(4)
        shares=last.div(totals.loc[last.index].clip(lower=1))
        # Require established offensive usage to avoid elevating fringe roles.
        if last.sum(axis=1).mean()<3 or shares.mean().max()<.10:continue
        by[pid]=shares.mean().to_dict()
        absent[pid]=dict(prior_played=int(participation.sum()),last_played_game=str(last.index[-1]),conditional_share=by[pid])
    return by,absent

def redistribute(u,h,eligible=None):
    out=u.copy();notes=[]
    for (gid,team),q in out.groupby(["game_id","team"],sort=False):
        profiles,meta=role_profiles(h,team)
        if eligible is not None:profiles={p:v for p,v in profiles.items() if (gid,team,p) in eligible}
        if not profiles:continue
        used=set()
        for market,g in q.groupby("metric"):
            known=g.unseen.eq(0)&~g.out_flag.astype(bool)
            w=g.redistribute.to_numpy(float).copy()
            # Restore conditional typical share for established returners,
            # shrink 25% toward baseline; remove mass from other candidates.
            restore=np.array([known.iloc[i] and pid in profiles and profiles[pid][market]>w[i] for i,pid in enumerate(g.player_id)])
            if not restore.any():continue
            target=w.copy()
            for i in np.flatnonzero(restore):
                target[i]=.25*w[i]+.75*profiles[g.player_id.iloc[i]][market]
                used.add(g.player_id.iloc[i])
            budget=float(w[known].sum());other=known.to_numpy()&~restore
            # Leave a minimum 10% of known budget for other roles when present.
            cap=budget*(.9 if other.any() else 1.)
            if target[restore].sum()>cap:target[restore]*=cap/target[restore].sum()
            remaining=budget-target[restore].sum()
            if other.any():
                denom=w[other].sum()
                target[other]=remaining*w[other]/denom if denom>0 else remaining/other.sum()
            elif target[restore].sum()>0:target[restore]*=budget/target[restore].sum()
            np.testing.assert_allclose(target.sum(),w.sum(),atol=1e-8)
            out.loc[g.index,"redistribute"]=target
        for pid in used:notes.append(dict(game_id=gid,team=team,player_id=pid,**meta[pid]))
    out["pred"]=out.redistribute*out.team_total_pred
    np.testing.assert_allclose(out.groupby(GROUP).redistribute.sum(),1.,atol=1e-8)
    np.testing.assert_allclose(out.groupby(GROUP).pred.sum(),u.groupby(GROUP).pred.sum(),atol=1e-8)
    return out,notes

def backtest(p,s,u):
    rows=[];cohorts=[]
    for (yr,wk),q in u.loc[u.season.ge(2025)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=p.loc[p.game_id.isin(ids)]
        v,notes=redistribute(q,h)
        keys={tuple(z[k] for k in KEY) for z in notes}
        a=q[KEY+["metric","season","week","actual","redistribute","team_total_pred","unseen"]].copy()
        a["baseline"]=a.redistribute*a.team_total_pred
        a["revised"]=v.pred
        actual=p.loc[p.game_id.isin(q.game_id)].copy()
        actual["participated"]=actual[MARKETS].sum(axis=1)>0
        played=set(actual.loc[actual.participated,KEY].itertuples(index=False,name=None))
        a["return_candidate"]=[k in keys for k in a[KEY].itertuples(index=False,name=None)]
        a["actually_participated"]=[k in played for k in a[KEY].itertuples(index=False,name=None)]
        rows.append(a)
    z=pd.concat(rows,ignore_index=True);z["base_ae"]=(z.baseline-z.actual).abs();z["new_ae"]=(z.revised-z.actual).abs()
    for window,x in (("2025",z.loc[z.season.eq(2025)]),("2026",z.loc[z.season.eq(2026)]),("combined",z)):
        for cohort,g in (("all",x),("return_played",x.loc[x.return_candidate&x.actually_participated]),("return_absent",x.loc[x.return_candidate&~x.actually_participated])):
            for market,a in g.groupby("metric"):
                if a.empty:continue
                cohorts.append(dict(window=window,cohort=cohort,metric=market,n=len(a),base_mae=float(a.base_ae.mean()),revised_mae=float(a.new_ae.mean())))
    return z,cohorts

class Tests(unittest.TestCase):
    def test_return(self):
        p=pd.DataFrame([dict(game_id=str(i),team="X",player_id=pid,attempts=0,carries=c,targets=t) for i in range(8) for pid,c,t in [("A",15 if i<7 else 0,5 if i<7 else 0),("B",5 if i<7 else 20,0)]])
        prof,_=role_profiles(p,"X");self.assertAlmostEqual(prof["A"]["carries"],.75)
        u=pd.DataFrame(dict(game_id=["g"]*3,team=["X"]*3,player_id=["A","B",OTHER],metric=["carries"]*3,unseen=[0,0,1],out_flag=[False]*3,redistribute=[.1,.8,.1],team_total_pred=[20.]*3,pred=[2.,16.,2.]))
        v,n=redistribute(u,p);self.assertGreater(v.pred.iloc[0],10);self.assertAlmostEqual(v.pred.sum(),20);self.assertAlmostEqual(v.pred.iloc[2],2);self.assertEqual(len(n),1)

def main():
    root=Path("reports");out=root/"return_role";out.mkdir(parents=True,exist_ok=True)
    p=pd.read_parquet(root/"player_usage_research/player_usage_source.parquet")
    s=pd.read_parquet(root/"feature_family_ablation/retrieved_schedule.parquet");s=s.loc[s.season.ge(2016)].copy();s["kickoff"]=kickoff_utc(s)
    au=pd.read_parquet(root/"availability_audit/availability_predictions.parquet")
    z,metrics=backtest(p,s,au);z.to_parquet(out/"backtest.parquet",index=False)
    print("RETURN_BACKTEST",json.dumps(metrics),flush=True)
    # Returner cohort must improve carry MAE in both seasons; overall
    # MAE is diagnostic because availability remains unknown at prediction.
    checks=[v for v in metrics if v["cohort"]=="return_played" and v["metric"]=="carries" and v["window"] in ("2025","2026")]
    passed=len(checks)==2 and all(v["revised_mae"]<v["base_mae"] and v["n"]>=30 for v in checks)
    ready=root/"live_input_readiness";ex=root/"live_player_exact"
    h=pd.read_parquet(ready/"eligible_history.parquet");raw=pd.read_parquet(ready/"retrieved_player_stats.parquet")
    hp=prepare(raw,h,out)
    target=pd.read_csv(ready/"upcoming_games.csv");now=pd.Timestamp.now(tz="UTC")
    if pd.to_datetime(target.kickoff,utc=True).le(now).any():raise ValueError("Slate already started")
    review=json.loads((root/"live_availability_review/candidate_review.json").read_text())
    eligible={tuple(r[k] for k in KEY) for r in review if r["roster_status"]==["ACT"] and not r["other_teams"] and not set(x.upper() for x in r["injury_status"])&{"OUT","DOUBTFUL"}}
    u,e,t,b=[pd.read_parquet(ex/(k+".parquet")) for k in ("usage","efficiency","touchdowns","ppr_points")]
    v,notes=redistribute(u,hp,eligible)
    en=efficiency(eff_prepare(hp,raw,h),v);tn=touchdowns(td_prepare(hp,raw,h,out),v)
    bn=point_forecast(truth_panel(hp,raw,h),v,en,tn)
    if set(bn[KEY].itertuples(index=False,name=None))!=set(b[KEY].itertuples(index=False,name=None)):raise ValueError("Candidate mismatch")
    pp=pd.read_parquet(root/"ppr_research/ppr_predictions.parquet")
    mh=distribution_prepare(pp)
    qb=marginal_qb(bn,mh.loc[mh.game_id.isin(h.game_id)])
    comp=b[KEY+["component"]].merge(bn[KEY+["component"]],on=KEY,suffixes=("_old","_new"),validate="one_to_one")
    comp["delta"]=comp.component_new-comp.component_old
    comp=comp.merge(pd.DataFrame(review)[KEY+["name"]],on=KEY,validate="one_to_one")
    # Keep exact source snapshot and unchanged team score model. Re-run all
    # simulated paths against revised player workload, not just point means.
    for name,x in (("usage",v),("efficiency",en),("touchdowns",tn),("ppr_points",bn),("qb_distribution",qb)):
        x.to_parquet(out/(name+".parquet"),index=False)
    report=dict(mode="conditional_return_role",publication_allowed=False,season=int(target.season.iloc[0]),week=int(target.week.iloc[0]),games=len(target),players=len(bn),
       generated_at=now.isoformat(),validation_passed=passed,metrics=metrics,returners=len(notes),affected_games=int(comp.loc[comp.delta.abs()>1e-8,"game_id"].nunique()),
       limitations=["Conditional on return to recent established role; ACT roster not game-day confirmation. Zero-opportunity proxy is not verified participation or injury.",
        "Historical return cohorts selected by pregame absence proxy, then split by realized participation for evaluation only. All candidate outcomes also reported. QB marginal calibration not independently revalidated.",
        "No target actuals; team totals conserved. No manual Gibbs override."])
    (out/"returners.json").write_text(json.dumps(notes,indent=2)+"\n")
    comp.to_csv(out/"changes.csv",index=False)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RETURN_ROLE_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("metrics","limitations")}),flush=True)
    print("RETURN_ROLE_GIBBS",comp.loc[comp.player_id.eq("00-0039139")].to_json(orient="records"),flush=True)
    print("RETURN_ROLE_GIBBS_USAGE",v.loc[v.player_id.eq("00-0039139"),["metric","pred","redistribute"]].to_json(orient="records"),flush=True)
    if not passed:raise ValueError("Return cohort validation gate failed; do not replace baseline")
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
