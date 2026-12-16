"""Matched chronological dynamic-score experiment, research only.

No new target-game outcomes enter features before a strict one-hour cutoff.
Scheduled kickoff + assumed release delay is a scenario, NOT an archived vintage.
Use only compact features; do not carry over unverified full-panel efficiency.
"""
from pathlib import Path
import json,time,unittest
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from long_game_benchmark import KEY,Y,elo_features,ridge_fit,scores
from advanced_game_tournament import kalman_features,distribution,matched_summary
from hybrid_anchor_research import score_history

def event_features(d, delay=6, cutoff_hours=1, prior_week_only=False):
    # All candidates here use the same panel scope, including warmup exclusions.
    z=d.copy()
    z["kickoff"]=kickoff_utc(z)
    if z.kickoff.isna().any() or z.game_id.duplicated().any(): raise ValueError("Invalid schedule")
    z=z.sort_values(["kickoff","game_id"])
    teams=sorted(set(z.home_team)|set(z.away_team));ix={t:i for i,t in enumerate(teams)}
    n=len(teams);dim=2+2*n
    mu=np.r_[22.,2.,np.zeros(2*n)];P=np.diag(np.r_[9.,4.,np.full(2*n,16.)])
    elo={t:1500. for t in teams};history={t:[] for t in teams}
    pending=[];rows=[];last=None;year=None
    R=np.array([[100.,-5.],[-5.,100.]])
    def design(r):
        h,a=ix[r.home_team],ix[r.away_team]
        H=np.zeros((2,dim));H[0,[0,2+h,2+n+a]]=1;H[1,[0,2+a,2+n+h]]=1
        H[:,1]=np.array([.5,-.5])*(1-r.neutral)
        return H
    def advance(t):
        nonlocal P,last
        if last is not None:
            days=(t-last).total_seconds()/86400
            if days < -1e-9:raise ValueError("Nonmonotonic state clock")
            P+=np.diag(np.r_[.04,.02,np.full(2*n,.30)])*max(0.,days)/7
        last=t
    def release(entries):
        nonlocal mu,P
        # Process equal release times together, maintaining temporal ordering.
        for t,group in pd.DataFrame(entries,columns=["at","r","H","elo_change"]).groupby("at",sort=True):
            advance(t)
            rs=group.r.tolist();H=np.vstack(group.H.tolist())
            obs=np.array([[r.home_points,r.away_points] for r in rs]).ravel()
            cov=np.kron(np.eye(len(rs)),R)
            K=np.linalg.solve(H@P@H.T+cov,H@P).T
            mu+=K@(obs-H@mu);A=np.eye(dim)-K@H
            P=A@P@A.T+K@cov@K.T;P=(P+P.T)/2
            for r,change in zip(rs,group.elo_change):
                elo[r.home_team]+=change;elo[r.away_team]-=change
                history[r.home_team].append((r.kickoff,r.season,r.home_points,r.away_points))
                history[r.away_team].append((r.kickoff,r.season,r.away_points,r.home_points))
    # A prior-week-only branch would require out-of-sequence measurement handling
    # after a postponed game; use separate frozen weekly benchmark instead.
    if prior_week_only: raise ValueError("Use weekly_features for nominal-week benchmark")
    for k,g in z.groupby("kickoff",sort=True):
        cut=k-pd.Timedelta(hours=cutoff_hours)
        ready=[p for p in pending if p[0]<cut];pending=[p for p in pending if p[0]>=cut]
        if ready:release(ready)
        yr=int(g.season.iloc[0])
        if g.season.nunique()!=1:raise ValueError("Mixed seasons")
        if year!=yr:
            if pending:raise ValueError("Unexpected season overlap")
            if year is not None:
                f=np.r_[1.,1.,np.full(2*n,.67)]
                mu*=f;P=P*f[:,None]*f[None,:]+np.diag(np.r_[2.,1.,np.full(2*n,9.)])
                elo={t:1500+.67*(v-1500) for t,v in elo.items()}
            last=cut;year=yr
        advance(cut)
        for r in g.itertuples(index=False):
            H=design(r);p=H@mu;C=H@P@H.T
            ed=elo[r.home_team]-elo[r.away_team]+55*(1-r.neutral)
            row=dict(game_id=r.game_id,elo_diff=ed,kal_home=p[0],kal_away=p[1],
                kal_margin=p[0]-p[1],kal_total=p.sum(),
                kal_margin_var=float(np.array([1,-1])@C@np.array([1,-1])),
                kal_total_var=float(C.sum()))
            for side,team in (("home",r.home_team),("away",r.away_team)):
                past=sorted([v for v in history[team] if v[1]>=yr-1])
                for w in (3,8):
                    a=np.array([v[2:] for v in past[-w:]],float)
                    row[f"{side}_pf_{w}"]=a[:,0].mean() if len(a) else np.nan
                    row[f"{side}_pa_{w}"]=a[:,1].mean() if len(a) else np.nan
            rows.append(row)
            prob=1/(1+10**(-ed/400));actual=(1+np.sign(r.home_score-r.away_score))/2
            pending.append((k+pd.Timedelta(hours=delay),r,H,20*(actual-prob)))
    return pd.DataFrame(rows)

def safe_weekly_features(d,delay=6,cutoff_hours=1):
    """Keep weekly state transitions while excluding unreleased previous-week games.
    All games in a nominal week share its earliest scheduled forecast cutoff.
    Late results are incorporated at the first eligible later weekly cutoff.
    """
    z=d.copy();z["kickoff"]=kickoff_utc(z)
    if z.kickoff.isna().any() or z.game_id.duplicated().any():raise ValueError("Invalid schedule")
    teams=sorted(set(z.home_team)|set(z.away_team));idx={v:i for i,v in enumerate(teams)}
    n=len(teams);dim=2+2*n
    mu=np.r_[22.,2.,np.zeros(2*n)];P=np.diag(np.r_[9.,4.,np.full(2*n,16.)])
    elo={t:1500. for t in teams};history={t:[] for t in teams};pending=[];rows=[];prev=None;last=None
    def design(r):
        h,a=idx[r.home_team],idx[r.away_team];H=np.zeros((2,dim))
        H[0,[0,2+h,2+n+a]]=1;H[1,[0,2+a,2+n+h]]=1
        H[:,1]=np.array([.5,-.5])*(1-r.neutral)
        return H
    for (yr,wk),g in z.sort_values(["season","week","kickoff","game_id"]).groupby(["season","week"]):
        cut=g.kickoff.min()-pd.Timedelta(hours=cutoff_hours)
        if last is not None and cut<last:raise ValueError("Nonmonotonic nominal week cutoff")
        last=cut
        ready=[p for p in pending if p[0]<cut];pending=[p for p in pending if p[0]>=cut]
        # Apply all eligible outcomes before the next forecast, in one batch.
        if ready:
            rs=[p[1] for p in ready];H=np.vstack([p[2] for p in ready])
            y=np.array([[r.home_points,r.away_points] for r in rs]).ravel()
            R=np.kron(np.eye(len(rs)),np.array([[100.,-5.],[-5.,100.]]))
            K=np.linalg.solve(H@P@H.T+R,H@P).T
            mu+=K@(y-H@mu);A=np.eye(dim)-K@H;P=A@P@A.T+K@R@K.T;P=(P+P.T)/2
            for _,r,_,change in ready:
                elo[r.home_team]+=change;elo[r.away_team]-=change
                history[r.home_team].append((r.kickoff,r.season,r.home_points,r.away_points))
                history[r.away_team].append((r.kickoff,r.season,r.away_points,r.home_points))
        if prev is not None and prev!=yr:
            if pending:raise ValueError("Unexpected pending prior-season results")
            f=np.r_[1.,1.,np.full(2*n,.67)]
            mu*=f;P=P*f[:,None]*f[None,:]+np.diag(np.r_[2.,1.,np.full(2*n,9.)])
            elo={t:1500+.67*(v-1500) for t,v in elo.items()}
        P+=np.diag(np.r_[.04,.02,np.full(2*n,.30)]);prev=yr
        for r in g.itertuples(index=False):
            H=design(r);p=H@mu;C=H@P@H.T
            ed=elo[r.home_team]-elo[r.away_team]+55*(1-r.neutral)
            row=dict(game_id=r.game_id,elo_diff=ed,kal_home=p[0],kal_away=p[1],
                kal_margin=p[0]-p[1],kal_total=p.sum(),
                kal_margin_var=float(np.array([1,-1])@C@np.array([1,-1])),kal_total_var=float(C.sum()))
            for side,team in (("home",r.home_team),("away",r.away_team)):
                past=sorted([v for v in history[team] if v[1]>=yr-1])
                for w in (3,8):
                    a=np.array([v[2:] for v in past[-w:]],float)
                    row[f"{side}_pf_{w}"]=a[:,0].mean() if len(a) else np.nan
                    row[f"{side}_pa_{w}"]=a[:,1].mean() if len(a) else np.nan
            rows.append(row)
            prob=1/(1+10**(-ed/400));actual=(1+np.sign(r.home_score-r.away_score))/2
            pending.append((r.kickoff+pd.Timedelta(hours=delay),r,H,20*(actual-prob)))
    return pd.DataFrame(rows)

def weekly_features(d):
    return score_history(d).merge(elo_features(d)[["game_id","elo_diff"]],on="game_id",validate="one_to_one").merge(kalman_features(d),on="game_id",validate="one_to_one")

def point_folds(d,variants):
    rows=[];times=[]
    for name,f in variants.items():
        cols=[c for c in f if c!="game_id"]+["neutral","rest_diff"]
        base=d[KEY+Y+["neutral","rest_diff"]].merge(f,on="game_id",validate="one_to_one")
        if len(base)!=len(d):raise ValueError("Coverage mismatch")
        for yr in range(2013,2027):
            tr=base.loc[base.season.lt(yr)];te=base.loc[base.season.eq(yr)]
            if len(tr)<500 or te.empty:continue
            t=time.perf_counter();p=ridge_fit(tr,te,cols)
            times.append(dict(model=name,season=yr,seconds=time.perf_counter()-t))
            g=te[KEY+Y].copy();g["model"]=name;g["ph"]=p[:,0];g["pa"]=p[:,1];rows.append(g)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(times)

def grade(points):
    rows=[]
    for name,g in points.groupby("model"):
        for yr,t in g.groupby("season"):
            h=g.loc[g.season.between(yr-3,yr-1)]
            if len(h)<250:continue
            for r in t.itertuples(index=False):
                for local in (False,True):
                    a,w=distribution(r,h,local)
                    rows.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),
                        model=name+("_local" if local else ""),**scores(a,w,r.home_points,r.away_points)))
    return pd.DataFrame(rows)

class TestChronological(unittest.TestCase):
    def fixture(self):
        rows=[
            ["a",2020,1,"2020-09-15","20:00","A","B",24,10],
            ["b",2020,2,"2020-09-15","20:00","C","D",10,24],
            ["c",2020,2,"2020-09-16","03:00","A","C",10,24],
            ["d",2020,2,"2020-09-16","04:00","A","D",10,24]]
        x=pd.DataFrame(rows,columns=["game_id","season","week","gameday","gametime","home_team","away_team","home_points","away_points"])
        x.gameday=pd.to_datetime(x.gameday);x["neutral"]=0;x["rest_diff"]=0;x["location"]="Home"
        x["home_score"]=x.home_points;x["away_score"]=x.away_points
        return x
    def test_cutoff_and_simultaneity(self):
        d=self.fixture();a=event_features(d).set_index("game_id")
        d.loc[d.game_id.eq("a"),["home_points","home_score"]]=0
        b=event_features(d).set_index("game_id")
        pd.testing.assert_frame_equal(a.loc[["a","b","c"]],b.loc[["a","b","c"]])
        self.assertNotEqual(a.loc["d","kal_home"],b.loc["d","kal_home"])
        self.assertEqual(a.loc["d","home_pf_3"],24)
    def test_delay(self):
        d=self.fixture();a=event_features(d,24).set_index("game_id")
        self.assertTrue(pd.isna(a.loc["d","home_pf_3"]))
    def test_safe_weekly_no_unreleased_results(self):
        d=self.fixture();a=safe_weekly_features(d).set_index("game_id")
        d.loc[d.game_id.eq("a"),["home_points","home_score"]]=0
        b=safe_weekly_features(d).set_index("game_id")
        pd.testing.assert_frame_equal(a,b)
    def test_determinism(self):
        d=self.fixture();pd.testing.assert_frame_equal(event_features(d),event_features(d.iloc[::-1]))

def main():
    out=Path("reports/chronological_model");out.mkdir(parents=True,exist_ok=True)
    d=pd.read_parquet("reports/long_game_benchmark/panel.parquet")
    if d.game_id.duplicated().any():raise ValueError("Duplicate panel games")
    # Compare controlled weekly and chronological feature families with identical
    # scope and same ridge/distribution. Archived exact baseline differs in
    # pre-panel history scope and uses separate per-target fit.
    f={"weekly_matched":weekly_features(d),"weekly_safe6":safe_weekly_features(d,6),"weekly_safe24":safe_weekly_features(d,24)}
    for delay in (6,24,48):
        t=time.perf_counter();f["chrono_"+str(delay)]=event_features(d,delay)
        print("CHRONO_FEATURE_TIME",delay,time.perf_counter()-t,flush=True)
    p,t=point_folds(d,f);x=grade(p)
    for _,g in x.groupby(["season","model"]):
        if g.game_id.duplicated().any():raise ValueError("Duplicate forecasts")
    if x.groupby(["season","model"]).game_id.size().unstack().nunique(axis=1).gt(1).any():raise ValueError("Unmatched coverage")
    r=matched_summary(x,"weekly_matched")
    p.to_parquet(out/"point_forecasts.parquet",index=False);x.to_parquet(out/"distribution_scores.parquet",index=False)
    t.to_csv(out/"fit_runtime.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    result={"results":r,"limitations":["All candidates same panel scope, including initial warmup exclusions. Controlled weekly is not the exact archived production model.","One-hour cutoff, kickoff plus fixed release-delay scenarios; no actual historical publication timestamps or source vintages.","Safe weekly controls also change the score-history cutoff from date-only to earliest weekly forecast; chronological variants additionally change update frequency/time-based covariance. Cannot attribute all differences solely to leakage. Delayed measurements applied at release, not a full out-of-sequence state-space smoother.","Final-score Elo and regulation Kalman/score targets. Rest and venue are retrieved schedule fields without as-of revision history. Annual point fits, prior three-year out-of-sample residuals. 2026 exploratory only."]}
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("CHRONO_MODEL_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
