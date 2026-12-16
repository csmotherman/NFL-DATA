"""Final-score calibration: exact joint distributions, historical OT kernels.

Research only. Regular season; no claim of possession-level rule simulation.
NFL overtime eras: 2010-11 sudden death, 2012-16 modified 15 min,
2017-24 modified 10 min, 2025+ both possession opportunities / 10 min.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from long_game_benchmark import KEY,Y,scores
from advanced_game_tournament import distribution,matched_summary

MODELS={"compact_a100":False,"compact_a1000":False,"rich_half3":True}
FINAL=["home_score","away_score"]
def era(y):
    return 0 if y<2012 else 1 if y<2017 else 2 if y<2025 else 3
def validate(d):
    a=d[Y].to_numpy(float);b=d[FINAL].to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<a).any():raise ValueError("Invalid scoring ledger")
    if not np.equal(a,np.rint(a)).all() or not np.equal(b,np.rint(b)).all():raise ValueError("Noninteger scores")
    tied=a[:,0]==a[:,1]
    if (b[~tied]!=a[~tied]).any():raise ValueError("Non-tied regulation game changed in OT")
    return tied

def margin_bin(a):
    return np.minimum(np.abs(a[:,0]-a[:,1]).astype(int),15)
def total_bin(a):
    return np.digitize(a.sum(axis=1),[24,35,42,49,56,70])
def counts(a,w,fn,n):
    return np.bincount(fn(a),weights=w,minlength=n)
def factors(history,year):
    # Prior OOS support vs actual bin frequencies; 25 pseudo-games per bin
    # plus bounded ratios to prevent extreme key-number correction.
    prev=[v for y,v in history.items() if year-3<=y<year]
    if sum(v["n"] for v in prev)<250:return np.ones(16),np.ones(7)
    def ratio(key):
        obs=sum(v[key+"_obs"] for v in prev);pred=sum(v[key+"_pred"] for v in prev)
        return np.clip((obs+25)/(pred+25),.5,2.)
    return ratio("margin"),ratio("total")
def calibrated(a,w,fac,mode):
    m,t=fac;q=w.copy()
    if mode in ("margin","both"):q*=m[margin_bin(a)]
    if mode=="both":q*=t[total_bin(a)]
    return q/q.sum()
def compress(a,w):
    a=np.asarray(a,dtype=np.int64);w=np.asarray(w,float)
    if len(a)!=len(w) or (w<0).any() or not np.isfinite(w).all() or not np.isclose(w.sum(),1):raise ValueError("Invalid distribution")
    z,inv=np.unique(a,axis=0,return_inverse=True);p=np.bincount(inv,weights=w)
    keep=p>0
    return z[keep],p[keep]/p[keep].sum()
def ot_kernel(history,year,pred_margin,mode):
    # Only tied regulation games from earlier seasons. Home/away orientation
    # preserved. Era-specific empirical distribution shrunk to pooled history.
    h=history.loc[history.season.lt(year)&history.home_points.eq(history.away_points)].copy()
    if h.empty:raise ValueError("No prior overtime history")
    inc=h[FINAL].to_numpy(int)-h[Y].to_numpy(int)
    w=np.ones(len(h),float)
    if mode!="pooled":
        same=h.season.map(era).eq(era(year)).to_numpy()
        n=int(same.sum());w=np.full(len(h),1/(n+30)*30/len(h))
        if n:w[same]+=1/(n+30)
        if mode=="era_local":
            # Local analog uses only pregame forecast margins. Missing early
            # forecasts are allowed in the broad fallback component.
            m=h.ph.to_numpy(float)-h.pa.to_numpy(float)
            known=np.isfinite(m);q=np.where(known,np.exp(-.5*np.minimum(((m-pred_margin)/7.)**2,100)),0.)*w
            if q.sum()>0:w=.5*w+.5*q/q.sum()
    return compress(inc,w/w.sum())
def extend(a,w,inc,prob):
    a,w=compress(a,w)
    tied=a[:,0]==a[:,1];base=a[~tied];bw=w[~tied]
    if tied.any():
        z=(a[tied,None,:]+inc[None,:,:]).reshape(-1,2)
        zw=(w[tied,None]*prob[None,:]).ravel()
        base=np.vstack([base,z]);bw=np.r_[bw,zw]
    return compress(base,bw)
def direct_final(r,h):
    residual=h[FINAL].to_numpy(float)-h[["ph","pa"]].to_numpy(float)
    a=np.maximum(0,np.rint(np.array([r.ph,r.pa])+residual))
    return compress(a,np.full(len(a),1/len(a)))
def grade_one(a,w,h,away):
    q=scores(a,w,h,away)
    # Diagnostic probabilities for exact common absolute margin events.
    m=np.abs(a[:,0]-a[:,1]);actual=abs(h-away)
    for k in (0,3,7,10,14):
        prob=float(w[m==k].sum());q["key_"+str(k)+"_prob"]=prob;q["key_"+str(k)+"_actual"]=int(actual==k)
    return q
def evaluate(d,p):
    rows=[];otrows=[];calrows=[]
    for name,analog in MODELS.items():
        g=p.loc[p.model.eq(name)].merge(d[["game_id"]+FINAL],on="game_id",validate="one_to_one")
        # Include warmup OT games even before OOS forecasts exist.
        hist=d[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
        history={}
        for yr,t in g.groupby("season",sort=True):
            h=g.loc[g.season.between(yr-3,yr-1)]
            if len(h)<250:continue
            fac=factors(history,yr)
            stat={"n":len(t),"margin_obs":np.zeros(16),"margin_pred":np.zeros(16),"total_obs":np.zeros(7),"total_pred":np.zeros(7)}
            calrows.append(dict(model=name,season=int(yr),margin_factors=fac[0].tolist(),total_factors=fac[1].tolist()))
            for r in t.itertuples(index=False):
                a,w=distribution(r,h,analog);a,w=compress(a,w)
                y=np.array([[r.home_points,r.away_points]],int)
                for key,fn,n in (("margin",margin_bin,16),("total",total_bin,7)):
                    stat[key+"_obs"]+=counts(y,np.ones(1),fn,n);stat[key+"_pred"]+=counts(a,w,fn,n)
                for mode in ("none","margin","both"):
                    q=calibrated(a,w,fac,mode)
                    rp=float(q[a[:,0]==a[:,1]].sum());actual=int(r.home_points==r.away_points)
                    otrows.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name+"_"+mode,ot_prob=rp,ot_actual=actual,ot_brier=(rp-actual)**2,**grade_one(a,q,r.home_points,r.away_points)))
                    kernels=("pooled","era","era_local") if mode=="none" else ("era_local",)
                    for kind in kernels:
                        inc,prob=ot_kernel(hist,yr,r.ph-r.pa,kind)
                        v,z=extend(a,q,inc,prob)
                        rows.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name+"_"+mode+"_"+kind,**grade_one(v,z,r.home_score,r.away_score)))
                for label,(v,z) in (("no_ot",(a,w)),("direct_final",direct_final(r,h))):
                    rows.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name+"_"+label,**grade_one(v,z,r.home_score,r.away_score)))
            history[int(yr)]=stat
    return pd.DataFrame(rows),pd.DataFrame(otrows),calrows
def aggregate_keys(x):
    out=[]
    for window,z in (("2017_24",x.loc[x.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for name,g in z.groupby("model"):
            r=dict(window=window,model=name,n=len(g))
            for k in (0,3,7,10,14):
                p=g["key_"+str(k)+"_prob"];a=g["key_"+str(k)+"_actual"]
                r["key_"+str(k)]=dict(predicted=float(p.mean()),actual=float(a.mean()),brier=float(((p-a)**2).mean()))
            if "ot_prob" in g:r.update(ot_prob=float(g.ot_prob.mean()),ot_actual=float(g.ot_actual.mean()),ot_brier=float(g.ot_brier.mean()))
            out.append(r)
    return out
class Tests(unittest.TestCase):
    def test_mass_and_non_ties(self):
        a=np.array([[20,20],[21,17]]);w=np.array([.3,.7])
        v,q=extend(a,w,np.array([[3,0],[0,0],[0,6]]),np.array([.5,.2,.3]))
        self.assertAlmostEqual(q.sum(),1);self.assertAlmostEqual(q[(v==[21,17]).all(axis=1)].sum(),.7)
        self.assertAlmostEqual(q[v[:,0]==v[:,1]].sum(),.06)
    def test_no_future(self):
        h=pd.DataFrame({"season":[2024,2025],"home_points":[20,20],"away_points":[20,20],"home_score":[23,20],"away_score":[20,26],"ph":[21.,20.],"pa":[20.,21.]})
        a,w=ot_kernel(h,2025,0,"era_local")
        np.testing.assert_array_equal(a,[[3,0]]);np.testing.assert_allclose(w,[1.])
    def test_calibration(self):
        a=np.array([[20,20],[23,20]]);w=np.array([.1,.9]);m=np.ones(16);m[0]=2
        z=calibrated(a,w,(m,np.ones(7)),"margin")
        self.assertAlmostEqual(z.sum(),1);self.assertGreater(z[0],w[0])
    def test_era(self):
        self.assertEqual([era(y) for y in (2011,2012,2017,2025)],[0,1,2,3])

def main():
    root=Path("reports");out=root/"final_score_research";out.mkdir(parents=True,exist_ok=True)
    panel=root/"long_game_benchmark/panel.parquet";points=root/"recency_research/point_forecasts.parquet"
    d=pd.read_parquet(panel);p=pd.read_parquet(points);d["ot"]=validate(d)
    if d.game_id.duplicated().any():raise ValueError("Duplicate game")
    p=p.loc[p.model.isin(MODELS)].copy()
    if set(p.model)!=set(MODELS) or p.duplicated(["game_id","model"]).any():raise ValueError("Missing or duplicate candidate")
    truth=d.set_index("game_id")
    for _,g in p.groupby("model"):
        np.testing.assert_array_equal(g[Y].to_numpy(),truth.loc[g.game_id,Y].to_numpy())
    source=[]
    for y,g in d.groupby("season"):
        source.append(dict(season=int(y),era=era(y),games=len(g),ot=int(g.ot.sum()),final_ties=int(g.home_score.eq(g.away_score).sum())))
    x,reg,cal=evaluate(d,p)
    for data in (x,reg):
        if data.duplicated(["game_id","model"]).any():raise ValueError("Duplicate score")
        if data.groupby(["season","model"]).game_id.size().unstack().nunique(axis=1).gt(1).any():raise ValueError("Unmatched coverage")
    r=matched_summary(x,"compact_a100_none_era_local");rr=matched_summary(reg,"compact_a100_none")
    within=[]
    for name in MODELS:
        for row in matched_summary(x.loc[x.model.str.startswith(name+"_")],name+"_none_era_local"):
            row["reference"]=name+"_none_era_local";within.append(row)
    keys=aggregate_keys(x);regkeys=aggregate_keys(reg)
    x.to_parquet(out/"final_distribution_scores.parquet",index=False);reg.to_parquet(out/"regulation_distribution_scores.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"final_comparisons.csv",index=False);pd.DataFrame(rr).to_csv(out/"regulation_comparisons.csv",index=False);pd.DataFrame(within).to_csv(out/"within_model_comparisons.csv",index=False)
    report=dict(final=r,regulation=rr,within=within,final_keys=keys,regulation_keys=regkeys,source=source,calibration_factors=cal,
      input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [panel,points]},
      limitations=["Exact finite joint score support; no Monte Carlo sampling required at this stage.",
      "Empirical OT increments only, not a clock/possession rule engine. 2025+ prior era sample sparse or absent; pooled fallback is a statistical approximation and cannot certify rule legality. No postseason.",
      "Calibration uses prior OOS seasons only; 25 pseudo-games per absolute margin/total bin, ratios bounded .5–2. Margins and totals are reweighted jointly on existing support, not created independently. Cannot recover absent support.",
      "Direct final residual control uses regulation point anchor, not a refit final-score model. All historical periods repeatedly inspected; no deployment or betting claim."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("FINAL_SCORE_RESULTS",json.dumps(r),flush=True);print("FINAL_WITHIN",json.dumps(within),flush=True);print("REGULATION_RESULTS",json.dumps(rr),flush=True)
    print("OT_SOURCE",json.dumps(source),flush=True);print("OT_CALIBRATION",json.dumps(regkeys),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
