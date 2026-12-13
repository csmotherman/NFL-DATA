"""Pregame Week 14 2026 research forecast, frozen before Sunday kickoff.
Regulation only. No current week results, market, injuries, weather or props.
"""
import json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from regulation_prototype import Sampler,opening_pairs,prior,OPEN
from regulation_adaptation import AdaptedSampler,scoring_profiles,matchup_theta
from hybrid_script_research import record_path,score_vector
from hybrid_anchor_research import score_history,anchor_weights
from script_family_volume import Profiles,aggregate
from matchup_joint_research import prepare
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def forecast(draws=512):
    configure_cache(Path(".nfl_cache"))
    fs=[];ops=[];truth=[]
    cut=pd.Timestamp("2026-12-10")
    for year in range(2020,2027):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")].copy();s["gameday"]=pd.to_datetime(s.gameday)
        if year==2026:
            upcoming=s.loc[s.week.eq(14)&s.gameday.ge("2026-12-13")&s.gameday.le("2026-12-14")].copy()
        z=pd.read_parquet(f"reports/half_boundary/half_intervals_{year}.parquet")
        s=s.loc[s.game_id.isin(z.game_id)&s.gameday.lt(cut)&((s.season<2026)|s.week.lt(14))]
        z=z.loc[z.game_id.isin(s.game_id)]
        fs.append(prepare(z,s));ops.append(opening_pairs(z,s))
        pts=z.groupby("game_id")[["home_points","away_points"]].sum().reset_index()
        truth.append(s[["game_id","season","week","gameday","home_team","away_team"]].merge(pts,on="game_id",validate="one_to_one"))
    if len(upcoming)!=14:raise ValueError("Expected 14 remaining games, found "+str(len(upcoming)))
    t=pd.concat(truth,ignore_index=True);x=pd.concat(fs,ignore_index=True);o=pd.concat(ops,ignore_index=True)
    h=pd.concat([t,upcoming[["game_id","season","week","gameday","home_team","away_team"]]],ignore_index=True)
    h=h.merge(score_history(h),on="game_id",validate="one_to_one")
    cols=[c for c in h if c.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]
    tr=h.loc[h.season.between(2023,2025)]
    model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.)).fit(tr[cols],tr[["home_points","away_points"]])
    test=h.loc[h.game_id.isin(upcoming.game_id)].copy()
    pred=np.maximum(0,model.predict(test[cols]))
    test["anchor_home"]=pred[:,0];test["anchor_away"]=pred[:,1]
    train=prior(x,2026,14,cut);recent=train.loc[train.season.ge(2025)]
    op=prior(o,2026,14,cut);op=op.loc[op.season.ge(2025)]
    openings=np.stack([op[[f"{k}_{half}" for k in OPEN]].to_numpy(float) for half in (1,2)],axis=1)
    b=Sampler(train);r=Sampler(recent);profiles=scoring_profiles(recent)
    hist=pd.read_parquet("reports/script_family_volume/historical_family_intervals.parquet")
    hist=prior(hist,2026,14,cut);hist=hist.loc[hist.source_drive_eligible&hist.start_state_valid&hist.clock_order_valid&hist.scrim.gt(0)]
    family=Profiles(hist)
    result=[];saved=[]
    for row in test.itertuples(index=False):
        home,away=row.home_team,row.away_team
        rng=np.random.default_rng(426+sum((i+1)*ord(c) for i,c in enumerate(row.game_id)))
        ix=rng.integers(len(openings),size=draws)
        sampler=AdaptedSampler(b,r,matchup_theta(profiles,home,away))
        paths=[record_path(sampler,openings[i],home,away,rng) for i in ix]
        a=np.stack([v for v,_ in paths]);scores=score_vector(a)
        target=np.array([row.anchor_home,row.anchor_away])
        w=anchor_weights(scores,target)
        events=pd.DataFrame([(j,*e) for j,(_,trace) in enumerate(paths) for e in trace],columns=["draw","half","offense","clock","field","lead","points_for","points_against","elapsed","terminal","next_field","same_offense","snaps"])
        q=family.probability(events,home,away)["context"]
        db=binom.ppf(rng.uniform(1e-9,1-1e-9,len(q)),events.snaps.to_numpy(float),np.clip(q,.01,.99)).astype(int)
        v=aggregate(events,draws,db,home,away)
        if not np.array_equal(v[:,0]+v[:,1],a[:,4]) or not np.array_equal(v[:,2]+v[:,3],a[:,5]):raise ValueError("Snap conservation")
        margin=scores[:,0]-scores[:,1];total=scores.sum(axis=1)
        def quant(d,p):
            i=np.argsort(d);return float(d[i[min(np.searchsorted(np.cumsum(w[i]),p),len(i)-1)]])
        result.append(dict(game_id=row.game_id,home=home,away=away,home_score=float(w@scores[:,0]),away_score=float(w@scores[:,1]),home_win=float(w[margin>0].sum()),away_win=float(w[margin<0].sum()),tie=float(w[margin==0].sum()),total80=[quant(total,.1),quant(total,.9)],margin80=[quant(margin,.1),quant(margin,.9)],half_home=float(w@a[:,0]),half_away=float(w@a[:,1]),home_db=float(w@v[:,0]),home_run=float(w@v[:,1]),away_db=float(w@v[:,2]),away_run=float(w@v[:,3]),ess=float(1/(w@w)),anchor_home=row.anchor_home,anchor_away=row.anchor_away))
        d=pd.DataFrame(np.column_stack([scores,a,v,w]),columns=["home_score","away_score","home_h1","away_h1","home_h2","away_h2","home_snaps","away_snaps","home_starts","away_starts","home_db","home_run","away_db","away_run","weight"]);d["game_id"]=row.game_id;saved.append(d)
        print("W14_GAME",json.dumps(result[-1]),flush=True)
    out=Path("reports/week14_simulation");out.mkdir(parents=True,exist_ok=True)
    pd.concat(saved,ignore_index=True).to_parquet(out/"draws.parquet",index=False)
    pd.DataFrame(result).to_csv(out/"forecasts.csv",index=False)
    (out/"report.json").write_text(json.dumps({"draws_per_game":draws,"cutoff":"Before Week 14; schedule Sunday/Monday only","historical_2026_games":int(t.season.eq(2026).sum()),"results":result,"limitations":["Regulation only; ties unresolved. Basic score anchor, not advanced efficiency anchor. Context-only family rate selected from retrospective results. No injuries, current QB availability, weather, odds, individual props or complete NFL rule consistency. Frozen historical interval artifact, possibly stale; report coverage. Research only."]},indent=2)+"\n")
    print("W14_COMPLETE",json.dumps({"games":len(result),"draws":draws,"historical_2026_games":int(t.season.eq(2026).sum())}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--draws",type=int,default=512);a=p.parse_args();forecast(a.draws)
