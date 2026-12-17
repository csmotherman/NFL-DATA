"""Player efficiency: recursive positional defense effects versus unadjusted player form.
Candidate universe and projected opportunity totals pinned to Phase22. No target
game participants, positions, or opportunity counts used as predictors.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,diags,vstack
from scipy.sparse.linalg import lsmr
from snapshot_loader import player_stats
from data_contract import normalize_teams
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from player_usage_research import ANON,OTHER

SPECS={"pass_yards":("attempts","passing_yards",None),"completions":("attempts","completions",(0.,1.)),
       "rush_yards":("carries","rushing_yards",None),"rec_yards":("targets","receiving_yards",None),
       "receptions":("targets","receptions",(0.,1.))}
USAGE={"attempts":"last_game","carries":"recent_blend","targets":"boost"}
KEY=["game_id","team","player_id"]
HALVES=(3,6,10)

def pos(x):
    return x.fillna("UNK").astype(str).str.upper().replace({"FB":"RB","HB":"RB"}).where(lambda v:v.isin(["QB","RB","WR","TE"]),"OTHER")

def prepare(archive,raw,s):
    # Reuse exactly the identified player-game keys and counts from audited
    # Phase21. New retrieved efficiency outcomes must match those counts.
    a=archive.loc[~archive.player_id.eq(ANON)].copy()
    cols=list(dict.fromkeys(["attempts","carries","targets"]+[v[1] for v in SPECS.values()]))
    p=normalize_teams(raw)
    if "season_type" in p:p=p.loc[p.season_type.eq("REG")]
    p=p.loc[p.game_id.isin(s.game_id)&p.player_id.notna()&p.player_id.astype("string").str.strip().ne("").fillna(False)].copy()
    p["player_id"]=p.player_id.astype(str)
    if not set(KEY+cols)<=set(p):raise ValueError("Missing efficiency columns")
    if p.duplicated(KEY).any():raise ValueError("Duplicate raw player boxes")
    p=p[KEY+cols]
    for k in cols:p[k]=pd.to_numeric(p[k],errors="coerce")
    z=a.merge(p,on=KEY,suffixes=("","_retrieved"),how="outer",validate="one_to_one",indicator=True)
    if not z._merge.eq("both").all():raise ValueError("Player source key revision")
    for k in ("attempts","carries","targets"):
        np.testing.assert_allclose(z[k],z[k+"_retrieved"])
    z=z.drop(columns=["_merge"]+[k+"_retrieved" for k in ("attempts","carries","targets")])
    z["position"]=pos(z.position)
    for name,(den,num,bounds) in SPECS.items():
        ok=z[den].gt(0)
        if z.loc[ok,num].isna().any() or not np.isfinite(z.loc[ok,num]).all():raise ValueError("Missing positive-exposure outcome "+name)
        if bounds is not None and ((z.loc[ok,num]<0)|(z.loc[ok,num]>z.loc[ok,den])).any():raise ValueError("Impossible completion count "+name)
    return z.sort_values(["kickoff","game_id","team","player_id"])

def usage_panel(x):
    a=pd.concat([x.loc[x.metric.eq(m)&x.model.eq(model)] for m,model in USAGE.items()],ignore_index=True)
    if a.duplicated(KEY+["metric"]).any():raise ValueError("Duplicate opportunity predictions")
    return a

def design(h,q,fields):
    # Categories from history only; unseen player/team contributes zero.
    matrices=[]
    for frame in (h,q):
        rows=[np.arange(len(frame))];cols=[np.zeros(len(frame),int)];offset=1
        for field in fields:
            levels={v:i for i,v in enumerate(sorted(h[field].unique()))}
            k=frame[field].map(levels)
            ok=k.notna().to_numpy()
            rows.append(np.flatnonzero(ok));cols.append(offset+k.loc[ok].to_numpy(int));offset+=len(levels)
        rr=np.concatenate(rows);cc=np.concatenate(cols)
        matrices.append(csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(frame),offset)))
    return matrices

def ridge(h,q,y,w,fields,penalty):
    x,z=design(h,q,fields)
    # Normalize weights to mean prior opportunity mass per player-game.
    w=w/w.mean();root=np.sqrt(w)
    penalty_vector=np.full(x.shape[1],np.sqrt(penalty));penalty_vector[0]=0.
    a=vstack([x.multiply(root[:,None]),diags(penalty_vector)],format="csr")
    rhs=np.r_[root*y,np.zeros(x.shape[1])]
    fit=lsmr(a,rhs,atol=1e-7,btol=1e-7,maxiter=300)
    if fit[1]==7:raise ValueError("Ridge failed to converge")
    return np.asarray(z@fit[0])

def averages(h,q,y,w,den):
    league=float(np.average(y,weights=w))
    # Twenty opportunities of shrinkage. Estimate allowed deviations by
    # position, raw not adjusted for the quality of opposing players.
    def get(field):
        a=pd.DataFrame({"key":h[field].to_numpy(),"num":w*y,"mass":w}).groupby("key").sum()
        return q[field].map((a.num+20*league)/(a.mass+20)).fillna(league).to_numpy(float)
    player=get("player_id");allowed=get("opponent")
    return player,.5*(player+allowed),player+.5*(allowed-league)

def evaluate(p,u,s,out):
    rows=[];coverage=[]
    sched=s[["game_id","home_team","away_team"]]
    u=u.merge(sched,on="game_id",validate="many_to_one")
    u["opponent"]=np.where(u.team.eq(u.home_team),u.away_team,u.home_team)
    # All rows with positive opportunity outside the known candidate universe
    # remain in the Phase22 unknown bucket; no named projection invented.
    for (yr,wk),q in u.groupby(["season","week"],sort=True):
        tick=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=p.loc[p.game_id.isin(ids)].copy()
        last=h.drop_duplicates("player_id",keep="last").set_index("player_id").position
        # Age in team games rather than calendar weeks, assigned before
        # filtering positive opportunities or positional subgroups.
        g=h[["game_id","team","kickoff"]].drop_duplicates().sort_values(["kickoff","game_id"])
        g["age"]=g.groupby("team").cumcount(ascending=False)
        h=h.merge(g[["game_id","team","age"]],on=["game_id","team"],validate="many_to_one")
        for name,(market,num,bounds) in SPECS.items():
            z=q.loc[q.metric.eq(market)].copy()
            unknown=z.loc[z.unseen.eq(1)]
            coverage.append(dict(season=int(yr),week=int(wk),metric=name,unknown_actual=float(unknown.actual.sum()),actual=float(z.actual.sum()),unknown_pred=float(unknown.pred.sum()),pred=float(z.pred.sum())))
            z=z.loc[z.unseen.eq(0)].copy()
            z["position"]=z.player_id.map(last).fillna("OTHER")
            # Read target outcomes for scoring only; actual position never
            # joined into pregame candidate rows.
            actual=p.loc[p.game_id.isin(z.game_id),KEY+[market,num]].rename(columns={market:"source_den",num:"source_num"})
            z=z.merge(actual,on=KEY,how="left",validate="one_to_one")
            np.testing.assert_allclose(z.source_den.fillna(0),z.actual)
            if z.loc[z.actual.gt(0),"source_num"].isna().any():raise ValueError("Missing named outcome")
            z["actual_num"]=z.source_num.fillna(0)
            for position,b in z.groupby("position",sort=False):
                a=h.loc[h.position.eq(position)&h[market].gt(0)&h[num].notna()].copy()
                # Sparse positional history falls back to pooled market.
                pooled=len(a)<60
                if pooled:a=h.loc[h[market].gt(0)&h[num].notna()].copy()
                if a.empty:raise ValueError("No prior efficiency observations")
                den=a[market].to_numpy(float);y=a[num].to_numpy(float)/den
                candidates={}
                for half in HALVES:
                    w=den*np.exp2(-a.age.to_numpy(float)/half)
                    raw,blend,delta=averages(a,b,y,w,den)
                    candidates[f"player_half{half}"]=raw
                    candidates[f"raw_blend_half{half}"]=blend
                    candidates[f"raw_delta_half{half}"]=delta
                    for pen in (2.,10.):
                        for label,fields in (("player_ridge",["player_id"]),("team_ridge",["player_id","team"]),("recursive",["player_id","team","opponent"])):
                            candidates[f"{label}_half{half}_p{int(pen)}"]=ridge(a,b,y,w,fields,pen)
                for label,v in candidates.items():
                    if bounds is not None:v=np.clip(v,*bounds)
                    d=b[KEY+["season","week","position","actual","pred","actual_num"]].rename(columns={"actual":"actual_opportunities","pred":"pred_opportunities"}).copy()
                    d["metric"]=name;d["model"]=label;d["rate"]=v;d["forecast"]=v*d.pred_opportunities;d["conditional_forecast"]=v*d.actual_opportunities;d["pooled"]=int(pooled)
                    rows.append(d)
        if wk==1:print("PLAYER_EFFICIENCY_SEASON",json.dumps(dict(season=int(yr),seconds=time.perf_counter()-tick)),flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(coverage)

def summarize(x):
    out=[]
    for window,z in (("2019_24",x.loc[x.season.between(2019,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for metric,g in z.groupby("metric"):
            g=g.assign(loss=(g.forecast-g.actual_num).abs(),conditional=(g.conditional_forecast-g.actual_num).abs())
            for segment,a in [("all",g)]+[(p,g.loc[g.position.eq(p)]) for p in ("QB","RB","WR","TE")]:
                if a.empty:continue
                base=a.loc[a.model.eq("player_half6"),KEY+["loss"]].rename(columns={"loss":"base"})
                for model,b in a.groupby("model"):
                    j=b.merge(base,on=KEY,validate="one_to_one")
                    if len(j)!=len(base):raise ValueError("Unmatched efficiency predictions")
                    j["delta"]=j.loss-j.base
                    c=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                    boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                    exposure=float(j.actual_opportunities.sum())
                    out.append(dict(window=window,metric=metric,position=segment,model=model,n=len(j),mae=float(j.loss.mean()),
                      conditional_rate_mae=float(j.conditional.sum()/exposure) if exposure>0 else None,exposure=exposure,
                      bias=float((j.forecast-j.actual_num).mean()),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return out

class Tests(unittest.TestCase):
    def test_ridge(self):
        h=pd.DataFrame({"player_id":["A","A","B","B"],"team":["X","X","Y","Y"],"opponent":["C","D","C","D"]})
        y=np.array([6,4,2,0],float)
        z=ridge(h,h,y,np.ones(4),["player_id","opponent"],.01)
        np.testing.assert_allclose(z,y,atol=.03)
        q=pd.DataFrame({"player_id":["NEW"],"team":["NEW"],"opponent":["NEW"]})
        self.assertAlmostEqual(ridge(h,q,y,np.ones(4),["player_id","opponent"],.01)[0],3.)
    def test_pos(self):
        self.assertEqual(pos(pd.Series(["FB",None,"TE"])).tolist(),["RB","OTHER","TE"])

def main():
    root=Path("reports");out=root/"positional_efficiency";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"player_usage_research/player_usage_source.parquet",root/"adaptive_player_usage/adaptive_predictions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    a,u,s=[pd.read_parquet(p) for p in paths];s=normalize_teams(s);s=s.loc[s.game_id.isin(a.game_id)].copy();s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Bad schedule")
    raw=player_stats(sorted(s.season.unique().astype(int).tolist())).to_pandas()
    p=prepare(a,raw,s);u=usage_panel(u);tick=time.perf_counter()
    p.to_parquet(out/"efficiency_source.parquet",index=False)
    x,c=evaluate(p,u,s,out);x.to_parquet(out/"player_efficiency_predictions.parquet",index=False);c.to_csv(out/"candidate_coverage.csv",index=False)
    results=summarize(x);pd.DataFrame(results).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=results,seconds=time.perf_counter()-tick,source_rows=len(p),games=int(u.game_id.nunique()),sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
       limitations=["Known candidate universe from archived Phase22; unknown opportunities omitted from individual scoring and reported separately. Position based on latest released player observation, not target box. Sparse positions pool across roles. No point-in-time roster/injury data.",
        "Five efficiency markets, 27 variants, recency by offensive team games; prior opportunity-weighted rates and ridge player/team/opponent effects within position. Additive effects are not causal player talent or specific coverage matchup. Team and player effects partially confounded.",
        "Forecast counts use archived predicted opportunities; actual opportunity counts only in conditional diagnostic. Full game weekly box scores include OT. No slot/outside alignment, TDs or PPR distribution yet. Prior-only weekly cutoff, reused retrospective cohort, multiple exploratory comparisons; no simulation rerun or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("POSITIONAL_EFFICIENCY_RESULTS",json.dumps([r for r in results if r["position"]=="all"]),flush=True)
    print("POSITIONAL_EFFICIENCY_RUNTIME",json.dumps({"seconds":report["seconds"],"games":report["games"],"source_rows":len(p)}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
