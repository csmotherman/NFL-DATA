"""Conserved player opportunities and TD credits on paired team-budget paths.
Not an event-by-event football simulator: team budgets come from prior-only
archived forecast residuals. No actual target-game counts used for simulation.
"""
from pathlib import Path
import hashlib,json,time,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

N=1024
KEY=["game_id","team","player_id"]
MARKETS=["attempts","carries","targets","passing_tds","rushing_tds","receiving_tds"]
BUDGETS=MARKETS[:5]
PARENT={"passing_tds":"attempts","rushing_tds":"carries","receiving_tds":"targets"}
MODELS=["independent_poisson","conserved_multinomial","conserved_dirichlet8","conserved_dirichlet24"]
EPS=1e-12

def prepare(u,t,s):
    u=u[KEY+["season","week","metric","unseen","out_flag","actual","redistribute","team_total_pred"]].copy()
    u["mean"]=u.redistribute*u.team_total_pred
    t=t.loc[t.model.eq("team_share"),KEY+["season","week","metric","unseen","out_flag","actual_td","expected_td"]].rename(columns={"actual_td":"actual","expected_td":"mean"}).copy()
    t["redistribute"]=np.nan;t["team_total_pred"]=np.nan
    a=pd.concat([u,t],ignore_index=True)
    if set(a.metric)!=set(MARKETS) or a.duplicated(KEY+["metric"]).any():raise ValueError("Invalid archived candidates")
    if (a[["actual","mean"]]<0).any().any() or not np.isfinite(a[["actual","mean"]]).all().all():raise ValueError("Invalid count inputs")
    if not np.allclose(a.actual,np.rint(a.actual)):raise ValueError("Noninteger truth")
    if not a.groupby(["game_id","team","metric"]).unseen.sum().eq(1).all():raise ValueError("Missing unknown bucket")
    if (a.loc[a.out_flag,"mean"]>1e-9).any():raise ValueError("OUT with positive mean")
    a=a.merge(s[["game_id","home_team","away_team"]],on="game_id",validate="many_to_one")
    if not (a.team.eq(a.home_team)|a.team.eq(a.away_team)).all():raise ValueError("Team mismatch")
    a["side"]=np.where(a.team.eq(a.home_team),"home","away")
    g=a.groupby(["game_id","season","week","side","metric"],as_index=False)[["actual","mean"]].sum()
    wide=g.pivot(index=["game_id","season","week"],columns=["side","metric"],values=["actual","mean"])
    cols=[(v,side,m) for v in ("actual","mean") for side in ("home","away") for m in MARKETS]
    wide=wide.reindex(columns=pd.MultiIndex.from_tuples(cols))
    if wide.isna().any().any():raise ValueError("Incomplete team budget")
    wide.columns=["_".join(x) for x in cols];wide=wide.reset_index()
    for side in ("home","away"):
        for v in ("actual","mean"):
            np.testing.assert_allclose(wide[v+"_"+side+"_passing_tds"],wide[v+"_"+side+"_receiving_tds"],atol=1e-8)
    return a,wide

def budget_paths(mu,errors,rng):
    raw=np.rint(mu[None,:]+errors[rng.integers(len(errors),size=N)]).astype(int).reshape(N,2,len(BUDGETS))
    b=np.maximum(raw,0)
    # A receiving TD is paired with a passing TD and needs a simulated
    # target. Exceptional historical no-target credits remain actual truth,
    # not fabricated in these modeled ordinary scoring events.
    b[:,:,2]=np.minimum(b[:,:,2],b[:,:,0])
    b[:,:,3]=np.minimum(b[:,:,3],b[:,:,2])
    b[:,:,4]=np.minimum(b[:,:,4],b[:,:,1])
    return b,raw

def allocate(total,p,rng,concentration=None):
    p=np.asarray(p,float)
    if (p<0).any() or not np.isclose(p.sum(),1):raise ValueError("Invalid allocation probabilities")
    if concentration is None:w=np.broadcast_to(p,(len(total),len(p))).copy()
    else:
        w=np.zeros((len(total),len(p)))
        ok=p>0
        w[:,ok]=rng.gamma(np.maximum(p[ok]*concentration,1e-8),1.,size=(len(total),int(ok.sum())))
        mass=w.sum(1)
        w=np.where(mass[:,None]>EPS,w/np.maximum(mass[:,None],EPS),p)
    # Sequential binomial draws conserve integer total for varying budgets.
    out=np.zeros(w.shape,dtype=np.int32);left=np.asarray(total,int).copy()
    remaining=np.flip(np.cumsum(np.flip(w,axis=1),axis=1),axis=1)
    for k in range(len(p)-1):
        prob=np.divide(w[:,k],remaining[:,k],out=np.zeros(len(total)),where=remaining[:,k]>0)
        out[:,k]=rng.binomial(left,np.clip(prob,0,1));left-=out[:,k]
    out[:,-1]=left
    if (out[:,p==0]!=0).any():
        # Floating-point tail mass must never allocate to ruled-out players.
        dest=int(np.flatnonzero(p>0)[-1])
        out[:,dest]+=out[:,p==0].sum(1);out[:,p==0]=0
    np.testing.assert_array_equal(out.sum(1),total)
    return out

def allocate_td(total,capacity,rate,rng):
    cap=capacity.copy();out=np.zeros_like(cap)
    if (total>cap.sum(1)).any():raise ValueError("TD budget exceeds opportunity capacity")
    # Weighted sampling without replacement from realized opportunities;
    # fallback uniform per opportunity when fitted rate has no support.
    for k in range(int(total.max(initial=0))):
        ix=np.flatnonzero(total>k)
        w=cap[ix]*rate[None,:];mass=w.sum(1)
        w=np.where(mass[:,None]>EPS,w,cap[ix])
        c=np.cumsum(w,axis=1)
        u=rng.random(len(ix))*c[:,-1]
        choice=np.minimum((c<=u[:,None]).sum(1),cap.shape[1]-1)
        if (cap[ix,choice]<=0).any():raise ValueError("No TD capacity")
        out[ix,choice]+=1;cap[ix,choice]-=1
    np.testing.assert_array_equal(out.sum(1),total)
    if (out>capacity).any():raise ValueError("TD capacity violation")
    return out

def crps(x,y):
    v=np.sort(np.asarray(x,float),axis=0);n=len(v)
    return np.abs(v-y).mean(0)-((2*np.arange(n)-n+1)/n**2)@v

def team_setup(g):
    m={}
    for metric,a in g.groupby("metric"):
        a=a.sort_values("player_id")
        m[metric]=a
    for metric,parent in PARENT.items():
        if m[metric].player_id.tolist()!=m[parent].player_id.tolist():raise ValueError("TD parent candidate mismatch")
    return m

def generate(m,b,rng,name):
    draw={}
    if name=="independent_poisson":
        for k,a in m.items():draw[k]=rng.poisson(a["mean"].to_numpy(float),size=(N,len(a)))
        return draw
    conc={"conserved_multinomial":None,"conserved_dirichlet8":8.,"conserved_dirichlet24":24.}[name]
    for i,k in enumerate(MARKETS[:3]):
        a=m[k];w=a.redistribute.to_numpy(float)
        draw[k]=allocate(b[:,i],w,rng,conc)
    for k,parent in PARENT.items():
        num=m[k]["mean"].to_numpy(float);den=m[parent]["mean"].to_numpy(float)
        rate=np.divide(num,den,out=np.zeros_like(num),where=den>EPS)
        total=b[:,4 if k=="rushing_tds" else 3]
        draw[k]=allocate_td(total,draw[parent],rate,rng)
    np.testing.assert_array_equal(draw["passing_tds"].sum(1),draw["receiving_tds"].sum(1))
    for k,parent in PARENT.items():
        if (draw[k]>draw[parent]).any():raise ValueError("Player TD conservation")
    return draw

def evaluate(a,wide,s):
    rows=[];audit=[];groups={k:team_setup(g) for k,g in a.groupby(["game_id","side"],sort=False)}
    actual_cols=["actual_"+side+"_"+m for side in ("home","away") for m in BUDGETS]
    mean_cols=["mean_"+side+"_"+m for side in ("home","away") for m in BUDGETS]
    for (yr,wk),q in wide.loc[wide.season.ge(2020)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=wide.loc[wide.game_id.isin(ids)]
        if len(h)<100:raise ValueError("Insufficient prior paired residuals")
        errors=h[actual_cols].to_numpy(float)-h[mean_cols].to_numpy(float)
        for _,r in q.iterrows():
            gid=r.game_id;rng=np.random.default_rng(zlib.crc32(str(gid).encode()))
            budget,raw=budget_paths(r[mean_cols].to_numpy(float),errors,rng)
            audit.append(dict(game_id=gid,season=int(yr),week=int(wk),paths=N,changed_cells=int((budget!=raw).sum()),
                paths_adjusted=int((budget!=raw).any(axis=(1,2)).sum())))
            for i,side in enumerate(("home","away")):
                m=groups[(gid,side)]
                for name in MODELS:
                    d=generate(m,budget[:,i],rng,name)
                    mismatch=d["passing_tds"].sum(1)!=d["receiving_tds"].sum(1)
                    over=np.logical_or.reduce([(d[k]>d[parent]).any(1) for k,parent in PARENT.items()])
                    for metric,v in d.items():
                        p=m[metric];y=p.actual.to_numpy(float);known=~p.unseen.to_numpy(bool)
                        if (v[:,p.out_flag.to_numpy(bool)]!=0).any():raise ValueError("OUT allocation")
                        c=crps(v,y);lo,hi=np.quantile(v,[.1,.9],axis=0)
                        target=y.sum();sumdraw=v.sum(1)
                        rows.append(dict(game_id=gid,season=int(yr),week=int(wk),side=side,metric=metric,model=name,
                          known=int(known.sum()),crps_sum=float(c[known].sum()),cover_sum=int(((y>=lo)&(y<=hi)&known).sum()),
                          width_sum=float((hi-lo)[known].sum()),mae_sum=float(np.abs(v.mean(0)-y)[known].sum()),
                          team_crps=float(crps(sumdraw[:,None],np.array([target]))[0]),
                          mean_total=float(sumdraw.mean()),actual_total=float(target),credit_mismatch=int(mismatch.sum()),td_over_capacity=int(over.sum()),
                          brier_sum=float((((v>0).mean(0)-(y>0))**2)[known].sum())))
        if wk==1:print("CONSERVED_SEASON",json.dumps(dict(season=int(yr),prior_games=len(h))),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audit)

def summarize(x):
    rows=[]
    for window,z in (("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for (metric,model),g in z.groupby(["metric","model"]):
            n=int(g.known.sum());paths=len(g)*N
            rows.append(dict(window=window,metric=metric,model=model,team_games=len(g),known=n,
              crps=float(g.crps_sum.sum()/max(n,1)),mae=float(g.mae_sum.sum()/max(n,1)),coverage80=float(g.cover_sum.sum()/max(n,1)),
              width80=float(g.width_sum.sum()/max(n,1)),brier=float(g.brier_sum.sum()/max(n,1)),team_crps=float(g.team_crps.mean()),
              mean_total=float(g.mean_total.mean()),actual_total=float(g.actual_total.mean()),
              credit_mismatch_rate=float(g.credit_mismatch.sum()/paths),td_over_capacity_rate=float(g.td_over_capacity.sum()/paths)))
    return rows

class Tests(unittest.TestCase):
    def test_allocate(self):
        rng=np.random.default_rng(42);total=np.arange(20)
        for k in (None,8.,24.):
            z=allocate(total,[.7,.3,0],rng,k);np.testing.assert_array_equal(z.sum(1),total);self.assertTrue((z[:,2]==0).all())
    def test_td(self):
        cap=np.array([[2,1,0],[0,0,0],[0,3,1]])
        v=allocate_td(np.array([2,0,4]),cap,np.array([.2,.1,0]),np.random.default_rng(42))
        np.testing.assert_array_equal(v.sum(1),[2,0,4]);self.assertTrue((v<=cap).all())
    def test_crps(self):
        np.testing.assert_allclose(crps(np.array([[0.,4.],[2.,4.]]),np.array([1.,3.])),[.5,1.])

def main():
    root=Path("reports");out=root/"conserved_player_counts";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    u,t,s=[pd.read_parquet(f) for f in paths];s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    a,wide=prepare(u,t,s);tick=time.perf_counter()
    x,c=evaluate(a,wide,s);x.to_parquet(out/"scores.parquet",index=False);c.to_csv(out/"budget_audit.csv",index=False)
    wide.to_parquet(out/"team_budget_panel.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    audit=dict(games=len(c),paths=int(c.paths.sum()),adjusted_paths=int(c.paths_adjusted.sum()),adjusted_cells=int(c.changed_cells.sum()))
    report=dict(results=rows,audit=audit,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["2019 warmup, 2020–26 prior-only weekly cutoffs. Paired home/away team forecast residuals from archived counts; rounded nonnegative budgets, target<=attempt, pass TD<=target, rush TD<=carry. Report clipped path frequency. Exceptional historical TDs without targets retained in truth, not generated.",
       "Independent Poisson vs conserved multinomial and Dirichlet-multinomial (concentrations8/24); 1024 draws per game/model. Same budget draws for conserved variants. Player allocation from Phase25 shares, TD conditional capacity weighting from Phase26 mean rates, unknown bucket retained. OUT zero enforced when available.",
       "Player-level metrics include zero-usage candidates, unknown bucket excluded from named metrics but included in team totals. No paired intervals yet; fixed concentration exploratory. No complete receptions, yards, score, clock, or play-by-play conservation. No prospective holdout or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CONSERVED_RESULTS",json.dumps(rows),flush=True)
    print("CONSERVED_AUDIT",json.dumps(audit),flush=True)
    print("CONSERVED_RUNTIME",json.dumps({"seconds":report["seconds"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
