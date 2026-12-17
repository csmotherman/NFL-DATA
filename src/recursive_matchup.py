"""Recent schedule-adjusted offense/defense ratings, tested prior-only.

Joint ridge model y = league + offense + defense_allowed + home effect.
Solves the recursive adjustment fixed point directly, rather than repeatedly
retraining a black box. All opponent ratings at a forecast cutoff are fit
only to games released before that cutoff. No sportsbook or target actuals.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

# Raw boxscore measures; passing yards are net per box dropback, carries
# include scrambles/kneels where counted by the source. Not official PBP style.
METRICS={
 "pass_yards_per_dropback":("off_pass_yd_db","off_dropbacks",None),
 "rush_yards_per_carry":("off_rush_yd_att","off_carries",None),
 "pass_epa_per_dropback":("off_pass_epa_db","off_dropbacks",None),
 "rush_epa_per_carry":("off_rush_epa_att","off_carries",None),
 "completion_rate":("off_completion_rate","off_attempts",(0,1)),
 "sack_rate":("off_sack_rate","off_dropbacks",(0,1)),
 "dropback_rate":("off_pass_rate","off_plays",(0,1)),
 "plays":("off_plays",None,(0,np.inf)),
 "attempts":("off_attempts",None,(0,np.inf)),
 "carries":("off_carries",None,(0,np.inf)),
}
RULES={"last3":(3,None),"last5":(5,None),"last8":(8,None),"half3":(32,3),"half6":(32,6),"half10":(32,10)}
PENALTIES=(2.,5.,10.)
BASE="raw_last8"
def weights(age,rule):
    cap,half=RULES[rule]
    return (age<cap).astype(float)*(1. if half is None else np.exp2(-age/half))

def prepare(t,s):
    s=s.loc[s.game_type.eq("REG")].copy() if "game_type" in s else s.copy()
    s=s.loc[s.home_score.notna()&s.away_score.notna()&(s.season.lt(2026)|s.week.lt(15))]
    s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Bad schedule")
    cols=["game_id","home_team","away_team","kickoff"]
    t=t.loc[t.game_id.isin(s.game_id)].merge(s[cols],on="game_id",validate="many_to_one")
    if t.duplicated(["game_id","team"]).any() or not t.groupby("game_id").size().eq(2).all() or set(t.game_id)!=set(s.game_id):raise ValueError("Missing team boxes")
    if not ((t.team.eq(t.home_team)&t.opponent_team.eq(t.away_team))|(t.team.eq(t.away_team)&t.opponent_team.eq(t.home_team))).all():raise ValueError("Team mismatch")
    t["home"]=np.where(t.team.eq(t.home_team),.5,-.5)
    if "location" in s:
        t.loc[t.game_id.isin(s.loc[s.location.astype(str).str.lower().eq("neutral"),"game_id"]),"home"]=0.
    return t.sort_values(["kickoff","game_id","team"]),s

def features(h,clubs):
    n=len(clubs);i=h.team.map(clubs).to_numpy(int);j=h.opponent_team.map(clubs).to_numpy(int)
    x=np.zeros((len(h),2*n+2));x[:,0]=1.;x[:,1]=h.home.to_numpy()
    x[np.arange(len(h)),2+i]=1.;x[np.arange(len(h)),2+n+j]=1.
    return x,i,j

def fit(x,y,w,penalty):
    # Ridge penalty in equivalent normalized game weights; leave intercept
    # unpenalized. Shrink home advantage by the same penalty. The joint normal
    # equations are the fixed point of alternating off/def residual updates.
    p=np.full(x.shape[1],penalty);p[0]=0.
    a=x.T@(x*w[:,None])+np.diag(p);b=x.T@(y*w)
    beta=np.linalg.solve(a,b)
    if not np.isfinite(beta).all():raise ValueError("Nonfinite ratings")
    return beta

def raw_forecast(y,den,wo,wd,i,j,qi,qj,n,shrink=0.):
    # Separately weighted recent offensive and allowed rates, blended 50/50.
    league=float(np.average(y,weights=den))
    def mean(k,w):
        mass=np.bincount(k,weights=w,minlength=n);num=np.bincount(k,weights=w*y,minlength=n)
        return np.divide(num+shrink*league,mass+shrink,out=np.full(n,league),where=(mass+shrink)>0)
    return .5*(mean(i,wo*den)[qi]+mean(j,wd*den)[qj])

def evaluate(t,s,out):
    clubs={v:i for i,v in enumerate(sorted(set(t.team)|set(t.opponent_team)))}
    n=len(clubs);rows=[];ratings=[]
    for (yr,wk),q in t.loc[t.season.ge(2017)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=t.loc[t.game_id.isin(ids)].copy()
        hx,hi,hj=features(h,clubs);qx,qi,qj=features(q,clubs)
        # Each offense and defense counts its own most recent games, accounting
        # for byes. One joint observation receives the mean of the two weights.
        ao=h.groupby("team",sort=False).cumcount(ascending=False).to_numpy()
        ad=h.groupby("opponent_team",sort=False).cumcount(ascending=False).to_numpy()
        for metric,(col,den_col,bounds) in METRICS.items():
            y=pd.to_numeric(h[col],errors="coerce").to_numpy(float)
            actual=pd.to_numeric(q[col],errors="coerce").to_numpy(float)
            den=np.ones(len(h)) if den_col is None else pd.to_numeric(h[den_col],errors="coerce").to_numpy(float)
            test_den=np.ones(len(q)) if den_col is None else pd.to_numeric(q[den_col],errors="coerce").to_numpy(float)
            ok=np.isfinite(y)&np.isfinite(den)&(den>0)
            valid=np.isfinite(actual)&np.isfinite(test_den)&(test_den>0)
            if ok.sum()<100:raise ValueError("Insufficient history "+metric)
            d=den[ok]/den[ok].mean()
            candidates={}
            for rule in RULES:
                wo=weights(ao[ok],rule);wd=weights(ad[ok],rule)
                candidates["raw_"+rule]=raw_forecast(y[ok],d,wo,wd,hi[ok],hj[ok],qi,qj,n)
                candidates["shrunk_"+rule]=raw_forecast(y[ok],d,wo,wd,hi[ok],hj[ok],qi,qj,n,4.)
                w=.5*(wo+wd)*d
                for p in PENALTIES:
                    label=f"recursive_{rule}_p{int(p)}"
                    b=fit(hx[ok],y[ok],w,p)
                    candidates[label]=qx@b
                    if rule in ("last5","half3","half6") and p==5.:
                        for team,i in clubs.items():
                            ratings.append(dict(season=int(yr),week=int(wk),metric=metric,model=label,team=team,league=float(b[0]),home_effect=float(b[1]),offense=float(b[2+i]),defense_allowed=float(b[2+n+i]),off_support=float(w[hi[ok]==i].sum()),def_support=float(w[hj[ok]==i].sum())))
            for label,pred in candidates.items():
                if bounds is not None:pred=np.clip(pred,*bounds)
                z=q.loc[valid,["game_id","season","week","team","opponent_team"]].copy()
                z["metric"]=metric;z["model"]=label;z["actual"]=actual[valid];z["pred"]=pred[valid];z["exposure"]=test_den[valid]
                rows.append(z)
        if wk==1:print("RECURSIVE_MATCHUP_SEASON",json.dumps(dict(season=int(yr),history=len(h))),flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(ratings)

def summarize(x):
    rows=[]
    for window,z in (("2017_24",x.loc[x.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for metric,m in z.groupby("metric"):
            m=m.assign(loss=(m.pred-m.actual).abs(),sq=(m.pred-m.actual)**2,bias=m.pred-m.actual)
            base=m.loc[m.model.eq(BASE),["game_id","team","loss"]].rename(columns={"loss":"base"})
            for name,g in m.groupby("model"):
                j=g.merge(base,on=["game_id","team"],validate="one_to_one")
                if len(j)!=len(g) or len(j)!=len(base):raise ValueError("Unmatched")
                j["delta"]=j.loss-j.base
                v=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(v),size=(500,len(v)))
                boot=v["sum"].to_numpy()[ix].sum(1)/v["size"].to_numpy()[ix].sum(1)
                rows.append(dict(window=window,metric=metric,model=name,n=len(j),mae=float(j.loss.mean()),rmse=float(np.sqrt(j.sq.mean())),bias=float(j.bias.mean()),exposure_mae=float(np.average(j.loss,weights=j.exposure)),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_recursive(self):
        # Full factorial synthetic teams, exact additive signal. Strong
        # opposing offenses must not be misread as weak defense.
        x=np.array([[1,0,1,0,1,0],[1,0,1,0,0,1],[1,0,0,1,1,0],[1,0,0,1,0,1]],float)
        y=np.array([6,4,2,0],float);w=np.ones(4);p=.01
        b=fit(x,y,w,p);self.assertGreater(b[2],b[3]);self.assertGreater(b[4],b[5])
        np.testing.assert_allclose(x@b,y,atol=.03)
        # The direct solution satisfies the regularized recursive equations.
        grad=x.T@(w*(y-x@b))-np.r_[0,np.full(5,p)]*b
        np.testing.assert_allclose(grad,0,atol=1e-10)
    def test_recency(self):
        np.testing.assert_allclose(weights(np.array([0,3,6,9]),"half3"),[1,.5,.25,.125])
        np.testing.assert_allclose(weights(np.array([0,2,3]),"last3"),[1,1,0])

def main():
    root=Path("reports");out=root/"recursive_matchup";out.mkdir(parents=True,exist_ok=True)
    files=[root/"feature_family_ablation/retrieved_team_games.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    t,s=prepare(*[pd.read_parquet(f) for f in files])
    tick=time.perf_counter();x,r=evaluate(t,s,out)
    x.to_parquet(out/"matchup_predictions.parquet",index=False);r.to_parquet(out/"weekly_ratings.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=rows,seconds=time.perf_counter()-tick,source_games=int(t.game_id.nunique()),sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        limitations=["Prior-only weekly release cutoff, previous/current season; 2017–26 retrospective. Current retrieved historical source vintage, no publication timestamp proof.",
          "Joint additive regularized offensive production and defensive allowed effects; direct normal-equation solution equals the recursive residual fixed point, not a nonlinear matchup interaction or causal measure.",
          "Fixed last3/5/8 or exponential half3/6/10 weights by team games ago. Each joint observation receives average offense/defense recency weights; raw baseline uses each side's own weights, so support differs. Compare shrinkage controls and penalty variants. Rates trained using prior opportunity denominators; evaluation exposure-weighted MAE diagnostic uses observed exposure, not inputs.",
          "Box-score rates and counts include OT; no player-specific matchup, positional splits, injuries or PPR in this experiment. Multiple comparisons exploratory; no prospective holdout or production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    # Full comparisons exported; compact log reports all windows/candidates.
    print("RECURSIVE_MATCHUP_RESULTS",json.dumps(rows),flush=True)
    print("RECURSIVE_MATCHUP_RUNTIME",json.dumps({"seconds":report["seconds"],"games":int(x.game_id.nunique())}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
