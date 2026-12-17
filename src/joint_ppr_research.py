"""Joint fantasy residual copula benchmark, not a football event simulator.
All role slots selected from pregame candidate forecasts; no actual lineup oracle.
Marginal comparisons use same quantile grid across dependence candidates.
"""
from pathlib import Path
import hashlib,json,time,unittest,zlib
import numpy as np
import pandas as pd
from scipy.special import ndtri
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from ppr_distribution import prepare,weighted_quantile

N=1024
Q=(np.arange(N)+.5)/N
BINS=[2,5,10,15,20,30]
LIMITS={"QB":1,"RB":2,"WR":3,"TE":1}
SLOTS=[f"{side}_{pos}{rank}" for side in ("home","away") for pos,n in LIMITS.items() for rank in range(1,n+1)]
BASE="independent_stratified"
MODELS=["independent_local","independent_stratified","gaussian_copula","empirical_copula"]

def slots(a,s):
    a=a.merge(s[["game_id","home_team","away_team"]],on="game_id",validate="many_to_one")
    if not (a.team.eq(a.home_team)|a.team.eq(a.away_team)).all():raise ValueError("Team mismatch")
    a=a.loc[~a.out_flag&a.prior_pos.isin(LIMITS)].copy()
    a["side"]=np.where(a.team.eq(a.home_team),"home","away")
    a=a.sort_values(["game_id","side","prior_pos","blend75","player_id"],ascending=[True,True,True,False,True])
    a["rank"]=a.groupby(["game_id","side","prior_pos"]).cumcount()+1
    a=a.loc[a["rank"].le(a.prior_pos.map(LIMITS))].copy()
    a["slot"]=a.side+"_"+a.prior_pos+a["rank"].astype(str)
    a["bin"]=np.digitize(a.blend75,BINS)
    a["residual"]=a.actual-a.blend75
    if a.duplicated(["game_id","slot"]).any():raise ValueError("Duplicate role slot")
    return a

def local_quantiles(h,q,stratified):
    # Same residual local shrinkage as Phase28, with optional prior5 stratum.
    rows=[]
    for r in q.itertuples(index=False):
        p=h.loc[h.prior_pos.eq(r.prior_pos)]
        if stratified:
            k=p.loc[p.active_prior.eq(r.active_prior)]
            if len(k)>=100:p=k
        if p.empty:raise ValueError("No historical marginal support")
        w=100./len(p)+p.bin.eq(r.bin).to_numpy(float)
        rows.append(r.blend75+weighted_quantile(p.residual.to_numpy(),w,Q))
    return np.column_stack(rows)

def historical_copula(h):
    # Conditional residual ranks within released prior position/usage bins.
    # Slot-wise re-ranking corrects for different rank distributions after
    # selecting top pregame roles. Missing donor slots are never filled with
    # actual target outcomes.
    g=h.copy()
    key=["prior_pos","active_prior","bin"]
    rank=g.groupby(key).residual.rank(method="average")
    count=g.groupby(key).residual.transform("size")
    g["u"]=(rank-.5)/count
    wide=g.pivot(index="game_id",columns="slot",values="u").reindex(columns=SLOTS)
    for c in wide:
        ok=wide[c].notna()
        n=int(ok.sum())
        if n:wide.loc[ok,c]=(wide.loc[ok,c].rank(method="average")-.5)/n
    gaussian=pd.DataFrame(ndtri(wide.to_numpy(float)),columns=SLOTS,index=wide.index)
    corr=gaussian.corr(min_periods=30).fillna(0.).to_numpy(dtype=float,copy=True)
    np.fill_diagonal(corr,1.)
    # Shrink to identity, project to a positive definite correlation matrix.
    corr=.65*corr+.35*np.eye(len(SLOTS))
    vals,vec=np.linalg.eigh(corr)
    corr=(vec*np.maximum(vals,.05))@vec.T
    d=np.sqrt(np.diag(corr));corr=corr/d[:,None]/d[None,:]
    return wide.to_numpy(float),corr

def reorder(marginal,latent):
    # Latin hypercube reordering: every candidate has exactly the same
    # marginal quantiles, regardless of dependence model.
    if marginal.shape!=latent.shape:raise ValueError("Shape mismatch")
    order=np.argsort(latent,axis=0,kind="stable")
    out=np.empty_like(marginal)
    np.put_along_axis(out,order,marginal,axis=0)
    return out

def crps(draw,y):
    v=np.sort(np.asarray(draw,float),axis=0);n=len(v)
    return np.abs(v-y).mean(axis=0)-((2*np.arange(n)-n+1)/n**2)@v

def grade(draw,actual,side,active,rng):
    # Energy score: independent random pairing approximates the second
    # expectation. Use same pairing across dependence candidates.
    perm=rng.permutation(len(draw))
    scale=np.sqrt(draw.shape[1])
    es=(np.linalg.norm(draw-actual,axis=1).mean()-.5*np.linalg.norm(draw-draw[perm],axis=1).mean())/scale
    ii,jj=np.triu_indices(draw.shape[1],1)
    if len(ii):
        obs=np.sqrt(np.abs(actual[ii]-actual[jj]))
        predicted=np.sqrt(np.abs(draw[:,ii]-draw[:,jj])).mean(0)
        vs=float(((obs-predicted)**2).mean())
        both=((draw[:,ii]>=10)&(draw[:,jj]>=10)).mean(0)
        truth=(actual[ii]>=10)&(actual[jj]>=10)
        pair_brier=float(((both-truth)**2).mean())
    else:vs=0.;pair_brier=0.
    team=[]
    for k in ("home","away"):
        mask=side==k
        if mask.any():team.append(float(crps(draw[:,mask].sum(1)[:,None],np.array([actual[mask].sum()]))[0]))
    low,high=np.quantile(draw,[.1,.9],axis=0)
    c=crps(draw,actual)
    cover=(actual>=low)&(actual<=high)
    return dict(energy=float(es),variogram=vs,pair_brier=pair_brier,
        game_sum_crps=float(crps(draw.sum(1)[:,None],np.array([actual.sum()]))[0]),
        team_sum_crps=float(np.mean(team)),marginal_crps=float(c.mean()),
        active_n=int(active.sum()),active_crps_sum=float(c[active].sum()),
        active_cover_sum=int(cover[active].sum()),active_width_sum=float((high-low)[active].sum()),
        slots=draw.shape[1],marginal_cover=float(cover.mean()))

def evaluate(a,s):
    rows=[]
    for (yr,wk),q in a.loc[a.season.ge(2020)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=a.loc[a.game_id.isin(ids)]
        if h.game_id.nunique()<100:raise ValueError("Insufficient history")
        donor,corr=historical_copula(h)
        for gid,b in q.groupby("game_id",sort=False):
            b=b.sort_values("slot")
            ix=np.array([SLOTS.index(k) for k in b.slot])
            rng=np.random.default_rng(zlib.crc32(str(gid).encode()))
            seed=int(rng.integers(2**32))
            local=local_quantiles(h,b,False);strat=local_quantiles(h,b,True)
            independent=rng.random(strat.shape)
            gaussian=rng.multivariate_normal(np.zeros(len(ix)),corr[np.ix_(ix,ix)],size=N)
            sampled=donor[rng.integers(len(donor),size=N)][:,ix].copy()
            sampled=np.where(np.isfinite(sampled),sampled,rng.random(sampled.shape))
            # Tiny jitter breaks repeated donor ranks without inventing
            # between-slot dependence; marginal reordering is exact.
            sampled+=rng.uniform(-1e-8,1e-8,sampled.shape)
            actual=b.actual.to_numpy(float);side=b.side.to_numpy();active=b.active_prior.to_numpy(bool)
            cases={"independent_local":(local,independent),"independent_stratified":(strat,independent),
                   "gaussian_copula":(strat,gaussian),"empirical_copula":(strat,sampled)}
            for name,(marginal,latent) in cases.items():
                draw=reorder(marginal,latent)
                rows.append(dict(game_id=gid,season=int(yr),week=int(wk),model=name,
                    **grade(draw,actual,side,active,np.random.default_rng(seed))))
        if wk==1:print("JOINT_PPR_SEASON",json.dumps(dict(season=int(yr),prior_games=int(h.game_id.nunique()))),flush=True)
    return pd.DataFrame(rows)

def summarize(x):
    rows=[]
    for window,z in (("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        base=z.loc[z.model.eq(BASE),["game_id","energy","game_sum_crps","team_sum_crps"]]
        for model,g in z.groupby("model"):
            j=g.merge(base,on="game_id",suffixes=("","_base"),validate="one_to_one")
            if len(j)!=len(g) or len(j)!=len(base):raise ValueError("Unmatched joint forecast")
            row=dict(window=window,model=model,n=len(j),active_n=int(j.active_n.sum()))
            for k in ("energy","variogram","pair_brier","game_sum_crps","team_sum_crps","marginal_crps","marginal_cover"):
                row[k]=float(j[k].mean())
            for k in ("energy","game_sum_crps","team_sum_crps"):
                c=j.assign(delta=j[k]-j[k+"_base"]).groupby(["season","week"]).delta.agg(["sum","size"])
                idx=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                boot=c["sum"].to_numpy()[idx].sum(1)/c["size"].to_numpy()[idx].sum(1)
                row[k+"_delta"]=float((j[k]-j[k+"_base"]).mean());row[k+"_ci"]=np.quantile(boot,[.025,.975]).tolist()
            for k in ("crps","cover","width"):
                row["active_"+k]=float(j["active_"+k+"_sum"].sum()/max(j.active_n.sum(),1))
            rows.append(row)
    return rows

class Tests(unittest.TestCase):
    def test_reorder(self):
        a=np.array([[0,10],[1,11],[2,12]],float);b=np.array([[3,1],[2,3],[1,2]],float)
        z=reorder(a,b);np.testing.assert_allclose(np.sort(z,axis=0),a)
        np.testing.assert_allclose(z[:,0],[2,1,0])
    def test_crps(self):
        np.testing.assert_allclose(crps(np.array([[0,4],[2,4]]),np.array([1,3])),[.5,1])
    def test_copula(self):
        h=pd.DataFrame({"game_id":["a","a","b","b"],"slot":["home_QB1","home_WR1"]*2,"prior_pos":["QB","WR"]*2,"active_prior":[True]*4,"bin":[1]*4,"residual":[1.,2.,-1.,-2.]})
        d,c=historical_copula(h)
        self.assertEqual(d.shape,(2,len(SLOTS)));np.testing.assert_allclose(np.diag(c),1)
        self.assertGreater(np.linalg.eigvalsh(c).min(),0)
def main():
    root=Path("reports");out=root/"joint_ppr";out.mkdir(parents=True,exist_ok=True)
    src=root/"ppr_research/ppr_predictions.parquet";sched=root/"feature_family_ablation/retrieved_schedule.parquet"
    a=prepare(pd.read_parquet(src));s=pd.read_parquet(sched);s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    a["bin"]=np.digitize(a.blend75,BINS);a["residual"]=a.actual-a.blend75
    tick=time.perf_counter();a=slots(a,s);x=evaluate(a,s)
    x.to_parquet(out/"joint_scores.parquet",index=False);a.to_parquet(out/"selected_slots.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=rows,seconds=time.perf_counter()-tick,games=int(x.game_id.nunique()),paths_per_game=N,
      sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,sched)},
      limitations=["2019 warmup; 2020–26 retrospective weekly release gate. Top prior projected QB1/RB1–2/WR1–3/TE1 per side excluding known OUT; selected slots only, not entire roster or actual starters. Missing slots remain missing.",
       "Compare independent local residual, prior5-stratified local residual, Gaussian copula with fixed 35% identity shrinkage and empirical same-game donor copula. Historical conditional residual ranks computed on released history; missing donor slots filled independently. 1024 fixed marginal quantiles reordered, exact marginal equality for stratified models.",
       "Joint energy score (Monte Carlo random-pair second term), variogram, pair Brier and selected-player team/game sum CRPS. Scores are not team points. No causal play correlation, touchdown/yard conservation, event-level simulation or full game script integration. No verified recent injury feed or prospective validation. No production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("JOINT_PPR_RESULTS",json.dumps(rows),flush=True)
    print("JOINT_PPR_RUNTIME",json.dumps({"seconds":report["seconds"],"games":report["games"],"paths":N}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
