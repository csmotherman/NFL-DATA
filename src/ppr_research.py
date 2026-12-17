"""End-to-end named-candidate PPR backtest from pinned OOS component predictions.

Use the source's fantasy_points_ppr as scoring truth and model its residual
beyond the explicitly modeled yards/receptions/TDs. No target outcomes enter
the predictions. No simulation reruns. Candidate omissions scored separately.
"""
from pathlib import Path
import json,time,hashlib,unittest
import numpy as np
import pandas as pd
from snapshot_loader import player_stats
from data_contract import normalize_teams
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from positional_efficiency import pos
from player_usage_research import ANON

KEY=["game_id","team","player_id"]
RATE={"pass_yards":("attempts","recursive_half10_p2",.04),
      "rush_yards":("carries","recursive_half10_p10",.1),
      "rec_yards":("targets","player_ridge_half10_p2",.1),
      "receptions":("targets","player_ridge_half10_p2",1.)}
TD={"passing_tds":4.,"rushing_tds":6.,"receiving_tds":6.}
TRUTH={"passing_yards":.04,"rushing_yards":.1,"receiving_yards":.1,"receptions":1.,**TD}
ROLES=["QB","RB","WR","TE"]
BASE="last6"

def truth_panel(a,p,s):
    a=a.loc[~a.player_id.eq(ANON)].copy()
    p=normalize_teams(p)
    if "season_type" in p:p=p.loc[p.season_type.eq("REG")]
    p=p.loc[p.game_id.isin(s.game_id)&p.player_id.notna()&p.player_id.astype("string").str.strip().ne("").fillna(False)].copy()
    p["player_id"]=p.player_id.astype(str)
    fields=list(TRUTH)+["fantasy_points_ppr","attempts","carries","targets"]
    if not set(KEY+fields)<=set(p):raise ValueError("Missing PPR source fields")
    p=p[KEY+fields]
    for c in fields:p[c]=pd.to_numeric(p[c],errors="coerce")
    z=a.merge(p,on=KEY,suffixes=("","_new"),how="outer",indicator=True,validate="one_to_one")
    if not z._merge.eq("both").all():raise ValueError("Source identity revision")
    for k in ("attempts","carries","targets"):np.testing.assert_allclose(z[k],z[k+"_new"])
    if not np.isfinite(z[fields].to_numpy(float)).all():raise ValueError("Nonfinite PPR scoring fields")
    z["core"]=sum(z[k]*w for k,w in TRUTH.items())
    z["residual"]=z.fantasy_points_ppr-z.core
    z["position"]=pos(z.position)
    return z.drop(columns=["_merge"]+[k+"_new" for k in ("attempts","carries","targets")]).sort_values(["kickoff","game_id","team","player_id"])

def components(e,t,u):
    u=u.loc[u.unseen.eq(0)].copy()
    if u.duplicated(KEY+["metric"]).any():raise ValueError("Duplicate opportunities")
    u["adjusted"]=u.redistribute*u.team_total_pred;u["original"]=u.share*u.team_total_pred
    pool=u[KEY+["season","week"]].drop_duplicates()
    if pool.duplicated(KEY).any():raise ValueError("Inconsistent candidate weeks")
    flags=u.groupby(KEY,as_index=False).out_flag.max()
    pool=pool.merge(flags,on=KEY,validate="one_to_one")
    for name,(market,model,weight) in RATE.items():
        a=e.loc[e.metric.eq(name)&e.model.eq(model),KEY+["rate"]].copy()
        b=u.loc[u.metric.eq(market),KEY+["adjusted","original"]]
        a=a.merge(b,on=KEY,how="outer",indicator=True,validate="one_to_one")
        if not a._merge.eq("both").all():raise ValueError("Efficiency/usage candidate mismatch "+name)
        a[name]=weight*a.rate*a.adjusted;a[name+"_original"]=weight*a.rate*a.original
        pool=pool.merge(a[KEY+[name,name+"_original"]],on=KEY,how="left",validate="one_to_one")
    for metric,w in TD.items():
        for model,suffix in (("team_share",""),("player_rate_no_injury","_original")):
            a=t.loc[t.metric.eq(metric)&t.model.eq(model)&t.unseen.eq(0),KEY+["expected_td"]].copy()
            market={"passing_tds":"attempts","rushing_tds":"carries","receiving_tds":"targets"}[metric]
            b=u.loc[u.metric.eq(market),KEY]
            check=b.merge(a,on=KEY,how="outer",indicator=True,validate="one_to_one")
            if not check._merge.eq("both").all():raise ValueError("TD/usage candidate mismatch "+metric)
            a[metric+suffix]=w*a.expected_td
            pool=pool.merge(a[KEY+[metric+suffix]],on=KEY,how="left",validate="one_to_one")
    names=list(RATE)+list(TD)
    pool[names+[k+"_original" for k in names]]=pool[names+[k+"_original" for k in names]].fillna(0.)
    pool["component_core"]=pool[names].sum(axis=1)
    pool["component_original"]=pool[[k+"_original" for k in names]].sum(axis=1)
    return pool

def history_features(h,q):
    # Prior team-game windows include zero when a previously known candidate
    # did not record a player box. No selection by actual target-game usage.
    out=q.copy()
    for col in ("last3","last6","last8","decay3","residual_est","prior_pos"):
        out[col]=np.nan if col!="prior_pos" else "OTHER"
    last=h.drop_duplicates("player_id",keep="last").set_index("player_id").position
    out["prior_pos"]=out.player_id.map(last).fillna("OTHER")
    for team,idx in out.groupby("team").groups.items():
        a=h.loc[h.team.eq(team)]
        games=a.game_id.drop_duplicates().tolist()[-8:]
        b=a.loc[a.game_id.isin(games)]
        if not games:
            out.loc[idx,["last3","last6","last8","decay3","residual_est"]]=0.;continue
        ids=out.loc[idx,"player_id"]
        def matrix(col):
            return b.pivot(index="player_id",columns="game_id",values=col).reindex(index=ids,columns=games).fillna(0).to_numpy(float)
        v=matrix("fantasy_points_ppr");r=matrix("residual")
        for n in (3,6,8):out.loc[idx,"last"+str(n)]=v[:,-n:].mean(axis=1)
        weights=np.exp2(-np.arange(len(games)-1,-1,-1)/3)
        out.loc[idx,"decay3"]=v@weights/weights.sum()
        # Shrink unmodeled source-scoring residual toward zero.
        out.loc[idx,"residual_est"]=r@weights/(weights.sum()+4)
    return out

def evaluate(p,pool,s):
    rows=[];coverage=[]
    for (yr,wk),q in pool.groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=p.loc[p.game_id.isin(ids)]
        b=history_features(h,q)
        actual=p.loc[p.game_id.isin(q.game_id),KEY+["fantasy_points_ppr","core","position"]]
        # Measure missed positive fantasy points, including new players.
        miss=actual.merge(q[KEY],on=KEY,how="left",indicator=True,validate="one_to_one")
        for role,g in miss.loc[miss.position.isin(ROLES)].groupby("position"):
            positive=g.fantasy_points_ppr.clip(lower=0)
            coverage.append(dict(season=int(yr),week=int(wk),position=role,actual_rows=len(g),missed_rows=int(g._merge.eq("left_only").sum()),
              positive_points=float(positive.sum()),missed_positive_points=float(positive.loc[g._merge.eq("left_only")].sum())))
        b=b.merge(actual[KEY+["fantasy_points_ppr","core"]],on=KEY,how="left",validate="one_to_one")
        b["actual"]=b.fantasy_points_ppr.fillna(0.)
        b["actual_core"]=b.core.fillna(0.)
        b=b.loc[b.prior_pos.isin(ROLES)].copy()
        active=b.last6.ge(5)
        candidates={k:b[k].to_numpy(float) for k in ("last3","last6","last8","decay3")}
        for k in ("last3","last6","last8","decay3"):
            candidates[k+"_out"]=np.where(b.out_flag,0,candidates[k])
        candidates["component"]=np.where(b.out_flag,0,b.component_core+b.residual_est)
        candidates["component_core_only"]=b.component_core.to_numpy()
        candidates["component_original"]=b.component_original.to_numpy()+b.residual_est.to_numpy()
        candidates["blend25"]=.75*candidates["decay3_out"]+.25*candidates["component"]
        candidates["blend50"]=.5*candidates["decay3_out"]+.5*candidates["component"]
        candidates["blend75"]=.25*candidates["decay3_out"]+.75*candidates["component"]
        for name,v in candidates.items():
            z=b[KEY+["season","week","prior_pos","actual","actual_core","out_flag","last6"]].copy()
            z["active_prior"]=active.to_numpy();z["model"]=name;z["pred"]=v;rows.append(z)
        if wk==1:print("PPR_SEASON",json.dumps(dict(season=int(yr),prior_games=len(ids))),flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(coverage)

def summarize(x):
    rows=[]
    for window,z in (("2019_24",x.loc[x.season.between(2019,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for segment,g in (("all",z),("prior5",z.loc[z.active_prior])):
            for role,m in [("ALL",g)]+[(k,g.loc[g.prior_pos.eq(k)]) for k in ROLES]:
                if m.empty:continue
                m=m.assign(loss=(m.pred-m.actual).abs())
                base=m.loc[m.model.eq(BASE),KEY+["loss"]].rename(columns={"loss":"base"})
                for name,b in m.groupby("model"):
                    j=b.merge(base,on=KEY,validate="one_to_one")
                    if len(j)!=len(base):raise ValueError("Unmatched PPR rows")
                    j["delta"]=j.loss-j.base
                    c=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                    boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                    # Spearman across all same-week eligible candidates, not
                    # across positions when reporting a single position.
                    corr=[]
                    for _,w in j.groupby(["season","week"]):
                        if w.pred.nunique()>1 and w.actual.nunique()>1:
                            corr.append(w.pred.rank().corr(w.actual.rank()))
                    rows.append(dict(window=window,segment=segment,position=role,model=name,n=len(j),mae=float(j.loss.mean()),
                       rmse=float(np.sqrt(((j.pred-j.actual)**2).mean())),bias=float((j.pred-j.actual).mean()),
                       spearman=float(np.mean(corr)) if corr else None,delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_history_zero(self):
        h=pd.DataFrame(dict(team=["X","X"],game_id=["a","b"],player_id=["A","B"],position=["RB","RB"],fantasy_points_ppr=[10.,4.],residual=[-2.,0.]))
        q=pd.DataFrame(dict(team=["X"],player_id=["A"]))
        z=history_features(h,q);self.assertEqual(z.last6.iloc[0],5.);self.assertEqual(z.prior_pos.iloc[0],"RB")

def main():
    root=Path("reports");out=root/"ppr_research";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"player_usage_research/player_usage_source.parquet",root/"availability_audit/availability_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    a,u,e,t,s=[pd.read_parquet(f) for f in paths];s=normalize_teams(s);s=s.loc[s.game_id.isin(a.game_id)].copy();s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    p=truth_panel(a,player_stats(sorted(s.season.unique().astype(int).tolist())).to_pandas(),s)
    tick=time.perf_counter();pool=components(e,t,u);x,c=evaluate(p,pool,s)
    p.to_parquet(out/"ppr_source.parquet",index=False);x.to_parquet(out/"ppr_predictions.parquet",index=False);c.to_csv(out/"candidate_coverage.csv",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    coverage=c.groupby("position",as_index=False)[["actual_rows","missed_rows","positive_points","missed_positive_points"]].sum().to_dict("records")
    report=dict(results=rows,coverage=coverage,seconds=time.perf_counter()-tick,games=int(pool.game_id.nunique()),sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Source fantasy_points_ppr is scoring truth; explicit core includes 4pt pass TD,6pt rush/rec TD,1pt receptions,.04 pass yards,.1 rush/rec yards. Remaining source scoring residual predicted from prior team games, shrunk toward zero; no platform-specific scoring assertion.",
       "Phase24 rates multiplied by Phase25 adjusted volumes, Phase26 team-share TDs. Original variant differs in TD anchoring as well as injury adjustment; not isolated injury ablation. No current injury timestamps for 2025/26.",
       "Matched union of prior candidate identities, role from released history, missing actual box means zero recorded PPR. Players outside universe not scored individually; positive-point omissions reported. prior5 subset selected on pregame last6 mean >=5, not actual target result.",
       "Component selections previously inspected same retrospective years. Fixed blend challengers not independently validated; no pristine holdout, no fantasy distribution, no joint game/TD conservation, no production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PPR_COVERAGE",json.dumps(coverage),flush=True)
    print("PPR_RESULTS",json.dumps([r for r in rows if r["position"]=="ALL" or (r["segment"]=="prior5" and r["model"] in ("last6","decay3_out","component","blend50"))]),flush=True)
    print("PPR_RUNTIME",json.dumps({"seconds":report["seconds"],"games":report["games"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
