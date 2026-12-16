"""Long-history regulation forecast benchmark. 2010-26, annual outer folds.
Common games, prior-only features, residual distributions from earlier held-out
years. Compare archived 64-path hybrid on its matched 2025-26 subset.
No market features, no final-score/OT target mixing, no production promotion.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from nfl_edge import (configure_cache,load_data,normalize_schedule,build_team_game_stats,
    add_pregame_rolling,build_historical_dataset,BlendRegressor)
from football_drive_audit import scoring_ledger
from hybrid_anchor_research import score_history

KEY=["game_id","season","week","gameday","home_team","away_team"]
Y=["home_points","away_points"]
COLS="game_id play_id qtr season_type home_team away_team posteam defteam posteam_score defteam_score posteam_score_post defteam_score_post sp".split()
def regulation_labels(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate score records")
    p=scoring_ledger(p)
    p["bad"]=p.unknown_score_flag|p.negative_delta|(p.scoring_event&~p.qtr.ge(1))
    total=p.groupby("game_id").agg(h=("home_delta","sum"),a=("away_delta","sum"),bad=("bad","sum")).reset_index()
    reg=p.loc[p.qtr.between(1,4)].groupby("game_id")[["home_delta","away_delta"]].sum().reset_index().rename(columns={"home_delta":Y[0],"away_delta":Y[1]})
    z=s[KEY+["home_score","away_score"]].merge(total,on="game_id",how="left",validate="one_to_one").merge(reg,on="game_id",how="left",validate="one_to_one")
    ok=z.h.eq(z.home_score)&z.a.eq(z.away_score)&z.bad.eq(0)&z[Y].notna().all(axis=1)
    return z.loc[ok,KEY+Y],dict(games=len(s),reconciled=int(ok.sum()),excluded=z.loc[~ok,"game_id"].tolist())

def elo_features(s):
    # Elo is a simple opponent-adjusted baseline; updates only after each week.
    ratings={};rows=[];prev=None
    for (year,week),g in s.sort_values(["season","week","gameday"]).groupby(["season","week"]):
        if year!=prev:
            ratings={k:1500+.67*(v-1500) for k,v in ratings.items()};prev=year
        changes={}
        for r in g.itertuples(index=False):
            h=ratings.get(r.home_team,1500.);a=ratings.get(r.away_team,1500.)
            advantage=0 if str(r.location).lower()=="neutral" else 55
            delta=h-a+advantage
            prob=1/(1+10**(-delta/400))
            result=1 if r.home_score>r.away_score else 0 if r.home_score<r.away_score else .5
            rows.append(dict(game_id=r.game_id,elo_diff=delta,elo_home=h,elo_away=a))
            change=20*(result-prob)
            changes[r.home_team]=changes.get(r.home_team,0)+change;changes[r.away_team]=changes.get(r.away_team,0)-change
        for k,v in changes.items():ratings[k]=ratings.get(k,1500.)+v
    return pd.DataFrame(rows)

def panel():
    configure_cache(Path(".nfl_cache"))
    stats,s=load_data(list(range(2010,2027)));s=normalize_schedule(s)
    s=s.loc[s.home_score.notna()&s.away_score.notna()].copy()
    # Week 15 is not a completed observation even if rerun later.
    s=s.loc[s.season.lt(2026)|s.week.lt(15)]
    labs=[];audits=[]
    for year,g in s.groupby("season"):
        y,a=regulation_labels(nfl.load_pbp([int(year)]).select(COLS).to_pandas(),g)
        labs.append(y);audits.append(dict(season=int(year),**a));print("LONG_SCORE_AUDIT",json.dumps(audits[-1]),flush=True)
    truth=pd.concat(labs,ignore_index=True)
    tg=build_team_game_stats(stats.loc[stats.game_id.isin(s.game_id)],s)
    d,full=build_historical_dataset(s,add_pregame_rolling(tg))
    d=d.merge(truth[["game_id"]+Y],on="game_id",validate="one_to_one")
    d=d.merge(score_history(truth),on="game_id",validate="one_to_one").merge(elo_features(s),on="game_id",validate="one_to_one")
    core=[k for k in d if k.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]+["neutral","rest_diff"]
    eff=[k for k in full if any(v in k for v in ("epa","yd_","off_plays","plays_faced","pass_rate","turnover","sack_rate"))]
    sets={"league":["neutral"],"elo":core+["elo_diff"],"score":core,"efficiency":core+eff+["elo_diff"],"full":full+core+["elo_diff"]}
    return d,{k:list(dict.fromkeys(v)) for k,v in sets.items()},full,audits

def ridge_fit(tr,te,cols,decay=None):
    cols=[c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1]
    m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.))
    opts={} if decay is None else {"ridge__sample_weight":np.power(.5,(te.season.iloc[0]-1-tr.season.to_numpy())/decay)}
    m.fit(tr[cols],tr[Y],**opts)
    return np.maximum(0,m.predict(te[cols]))

def point_folds(d,groups,full):
    rows=[];timings=[]
    for year in range(2013,2027):
        te=d.loc[d.season.eq(year)]
        if te.empty:continue
        for group,cols in groups.items():
            for window in (3,5,99):
                # Do not count duplicate windows in early folds.
                tr=d.loc[d.season.between(max(2010,year-window),year-1)]
                if len(tr)<500:continue
                name=group+("_all" if window==99 else "_"+str(window)+"yr")
                start=time.perf_counter();p=ridge_fit(tr,te,cols)
                timings.append(dict(year=year,model=name,seconds=time.perf_counter()-start,train=len(tr)))
                z=te[KEY+Y].copy();z["model"]=name;z["ph"]=p[:,0];z["pa"]=p[:,1];rows.append(z)
            if group in ("efficiency","full"):
                tr=d.loc[d.season.lt(year)];start=time.perf_counter();p=ridge_fit(tr,te,cols,decay=3.)
                name=group+"_decay3";timings.append(dict(year=year,model=name,seconds=time.perf_counter()-start,train=len(tr)))
                z=te[KEY+Y].copy();z["model"]=name;z["ph"]=p[:,0];z["pa"]=p[:,1];rows.append(z)
        # The current production architecture refitted on regulation targets.
        tr=d.loc[d.season.between(2014,year-1)]
        if len(tr)>=500:
            start=time.perf_counter()
            m=BlendRegressor().fit(tr[full],tr.home_points-tr.away_points).predict(te[full])
            t=BlendRegressor().fit(tr[full],tr.home_points+tr.away_points).predict(te[full])
            p=np.maximum(0,np.column_stack([(t+m)/2,(t-m)/2]))
            name="production_blend";timings.append(dict(year=year,model=name,seconds=time.perf_counter()-start,train=len(tr)))
            z=te[KEY+Y].copy();z["model"]=name;z["ph"]=p[:,0];z["pa"]=p[:,1];rows.append(z)
        print("LONG_POINT_YEAR",year,len(te),flush=True)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(timings)

def crps(x,w,y):
    idx=np.argsort(x,kind="stable");x=x[idx];w=w[idx]
    return float(w@abs(x-y)-np.sum(w*x*(2*np.cumsum(w)-w-1)))
def scores(a,w,h,away):
    if not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Invalid weights")
    m=a[:,0]-a[:,1];t=a.sum(axis=1);ym=h-away;yt=h+away
    p=np.array([w[m<0].sum(),w[m==0].sum(),w[m>0].sum()])
    # Small fixed smoothing is applied equally across distribution sizes.
    p=.999*p+.001/3
    cls=int(np.sign(ym))+1
    def coverage(x,y):
        idx=np.argsort(x);cdf=np.cumsum(w[idx]);v=x[idx];lo=v[min(len(v)-1,np.searchsorted(cdf,.1))];hi=v[min(len(v)-1,np.searchsorted(cdf,.9))]
        return float(lo<=y<=hi),float(hi-lo)
    mc,mw=coverage(m,ym);tc,tw=coverage(t,yt)
    return dict(margin_mae=float(abs(w@m-ym)),total_mae=float(abs(w@t-yt)),margin_crps=crps(m,w,ym),total_crps=crps(t,w,yt),
        brier=float(np.square(p-np.eye(3)[cls]).sum()),logloss=float(-np.log(p[cls])),margin80=mc,total80=tc,margin_width80=mw,total_width80=tw,
        home_prob=float(p[2]),tie_prob=float(p[1]),home_actual=int(cls==2),tie_actual=int(cls==1),winner_correct=int(np.argmax(p)==cls))

def residual_paths(pred,history):
    # Enumerate all empirical paired residuals, no Monte Carlo needed.
    residual=history[Y].to_numpy(float)-history[["ph","pa"]].to_numpy(float)
    return np.maximum(0,np.rint(pred+residual))

def distribution_folds(points):
    out=[];saved={}
    for model,g in points.groupby("model"):
        for year,t in g.groupby("season"):
            h=g.loc[g.season.between(year-3,year-1)]
            if len(h)<250:continue
            for r in t.itertuples(index=False):
                a=residual_paths(np.array([r.ph,r.pa]),h);w=np.full(len(a),1/len(a))
                out.append(dict(game_id=r.game_id,season=int(year),week=int(r.week),model=model,**scores(a,w,r.home_points,r.away_points)))
                if year>=2025:saved[(model,r.game_id)]=(a,w)
    return pd.DataFrame(out),saved

def frozen_selector(x):
    # Choose only from previous completed OOS seasons; no 2026 selection.
    out=[]
    for year in sorted(x.season.unique()):
        tr=x.loc[x.season.between(year-3,year-1)]
        te=x.loc[x.season.eq(year)]
        if tr.empty:continue
        counts=tr.groupby("model").game_id.size()
        eligible=counts[counts.eq(counts.max())].index
        rank=tr.loc[tr.model.isin(eligible)].assign(loss=lambda z:z.margin_crps+z.total_crps).groupby("model").loss.mean().sort_values()
        if rank.empty:continue
        name=rank.index[0]
        z=te.loc[te.model.eq(name)].copy()
        if z.empty:continue
        z["selected_model"]=name;z["model"]="prior_oos_champion";out.append(z)
    return pd.concat(out,ignore_index=True)

def hybrid_match(d,dist,saved):
    p=pd.read_parquet("reports/hybrid_script/path_summaries.parquet")
    truth=d.set_index("game_id")
    rows=[];champ=dist.loc[dist.model.eq("prior_oos_champion")].set_index("game_id")
    for gid,g in p.groupby("game_id"):
        if gid not in truth.index or gid not in champ.index:continue
        r=truth.loc[gid];a=np.column_stack([g.home_h1+g.home_h2,g.away_h1+g.away_h2]);w=g.hybrid_weight.to_numpy(float)
        if len(a)!=64 or g.draw.duplicated().any():raise ValueError("Invalid archived support")
        v,q=saved[(champ.loc[gid,"selected_model"],gid)]
        variants={"hybrid64":(a,w),"raw64":(a,np.full(len(a),1/len(a))),"direct_champion":(v,q),
                  "equal_mix":(np.vstack([a,v]),np.r_[.5*w,.5*q])}
        for name,(a,w) in variants.items():rows.append(dict(game_id=gid,season=int(r.season),week=int(r.week),model=name,**scores(a,w,r.home_points,r.away_points)))
    return pd.DataFrame(rows)

def report(x):
    rows=[]
    metrics=["margin_mae","total_mae","margin_crps","total_crps","brier","logloss","margin80","total80","margin_width80","total_width80","winner_correct"]
    for year,g in x.groupby("season"):
        for name,z in g.groupby("model"):
            rows.append(dict(season=int(year),model=name,n=len(z),**{k:float(z[k].mean()) for k in metrics}))
    return rows

def paired(x,base):
    rows=[];rng=np.random.default_rng(42)
    for year,g in x.groupby("season"):
        b=g.loc[g.model.eq(base)].set_index("game_id")
        if b.empty:continue
        for name,v in g.groupby("model"):
            v=v.set_index("game_id");idx=v.index.intersection(b.index)
            if len(idx)<50:continue
            z=v.loc[idx];q=b.loc[idx]
            # Week-cluster resampling accounts partially for shared game-week conditions.
            delta=z.margin_crps+z.total_crps-q.margin_crps-q.total_crps
            sums=pd.DataFrame({"d":delta,"week":z.week}).groupby("week").d.agg(["sum","count"])
            ix=rng.integers(len(sums),size=(1000,len(sums)))
            boot=sums["sum"].to_numpy()[ix].sum(axis=1)/sums["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),model=name,baseline=base,n=len(idx),crps_delta=float(delta.mean()),delta95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    out=Path("reports/long_game_benchmark");out.mkdir(parents=True,exist_ok=True)
    d,groups,full,audits=panel();points,timing=point_folds(d,groups,full);dist,saved=distribution_folds(points)
    dist=pd.concat([dist,frozen_selector(dist)],ignore_index=True)
    hybrid=hybrid_match(d,dist,saved)
    annual=report(dist);matched=report(hybrid);deltas=paired(hybrid,"direct_champion")
    for name,x in (("panel",d),("point_forecasts",points),("distribution_scores",dist),("hybrid_matched_scores",hybrid)):x.to_parquet(out/(name+".parquet"),index=False)
    for name,x in (("annual",annual),("hybrid_matched",matched),("hybrid_deltas",deltas)):pd.DataFrame(x).to_csv(out/(name+".csv"),index=False)
    timing.to_csv(out/"runtime.csv",index=False)
    result=dict(audits=audits,annual=annual,hybrid_matched=matched,hybrid_deltas=deltas,limitations=["Regulation targets only; total scoreboard reconciled before using each game. Prior team statistics may include overtime, but never target-game outcomes. Score history excludes quarantined games. Annual model fits and previous three years of held-out residuals only; candidate choice uses earlier held-out seasons.","2010-26 direct benchmark; hybrid archive only 2025-26 and 64 paths. 10k improves sampling precision but is not itself a new predictive architecture. Fixed equal mixture is exploratory; no causal or fresh prospective validation.","Older source coverage may vary; no imputed labels, no market comparison, injuries, weather or overtime probabilities. 2026 repeatedly examined, not a pristine test set. Runtime records model fit/predict wall time, not end-to-end ingestion or equal-compute comparisons."])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("LONG_MATCHED",json.dumps(matched),flush=True);print("LONG_MATCHED_DELTAS",json.dumps(deltas),flush=True)
    print("LONG_2026",json.dumps([v for v in annual if v["season"]==2026]),flush=True)
    print("LONG_TIMING",timing.groupby("model").seconds.mean().to_json(),flush=True)
if __name__=="__main__":main()
