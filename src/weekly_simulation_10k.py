"""Weekly 10k regulation-path forecast using the verified hybrid sampler.
Prepare frozen inputs once, run independent game shards, combine audited outputs.
No overtime or player-level simulation in this stage. All paths retained.
"""
from pathlib import Path
import argparse,json,hashlib
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import nflreadpy as nfl
from scipy.stats import binom
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from data_contract import kickoff_utc
from half_boundary_research import build,COLS as HALF_COLS
from script_family_volume import observed,Profiles,aggregate,COLS as FAMILY_COLS
from matchup_joint_research import prepare as prepare_intervals
from regulation_prototype import Sampler,opening_pairs,prior,OPEN
from regulation_adaptation import AdaptedSampler,scoring_profiles,matchup_theta
from hybrid_script_research import record_path,score_vector
from hybrid_anchor_research import score_history,anchor_weights

ARCHIVE=Path("reports/half_boundary")
FAMILY=Path("reports/script_family_volume/historical_family_intervals.parquet")
INPUT=Path("reports/weekly_sim_inputs")
OUTPUT=Path("reports/weekly_simulation")
EVENTS=["draw","half","offense","clock","field","lead","points_for","points_against","elapsed","terminal","next_field","same_offense","snaps"]
PATHS=["home_h1","away_h1","home_h2","away_h2","home_snaps","away_snaps","home_starts","away_starts"]
VOLUME=["home_db","home_run","away_db","away_run"]
def weighted_quantile(x,w,p):
    i=np.argsort(x,kind="stable");return float(x[i[min(np.searchsorted(np.cumsum(w[i]),p),len(i)-1)]])
def score_summary(a,v,w):
    s=score_vector(a);m=s[:,0]-s[:,1];t=s.sum(axis=1)
    if len(w)!=len(a) or not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Invalid weights")
    h=float(w[m>0].sum());d=float(w[m<0].sum());tie=float(w[m==0].sum())
    ess=float(1/(w@w))
    return dict(home_score=float(w@s[:,0]),away_score=float(w@s[:,1]),home_reg_win=h,away_reg_win=d,reg_tie=tie,mean_margin=float(w@m),mean_total=float(w@t),margin80=[weighted_quantile(m,w,p) for p in (.1,.9)],total80=[weighted_quantile(t,w,p) for p in (.1,.9)],
        home_score80=[weighted_quantile(s[:,0],w,p) for p in (.1,.9)],away_score80=[weighted_quantile(s[:,1],w,p) for p in (.1,.9)],
        half_home=float(w@a[:,0]),half_away=float(w@a[:,1]),home_snaps=float(w@a[:,4]),away_snaps=float(w@a[:,5]),home_intervals=float(w@a[:,6]),away_intervals=float(w@a[:,7]),
        **{k:float(w@v[:,i]) for i,k in enumerate(VOLUME)},ess=ess,
        home_win_mc_se_approx=float(np.sqrt(np.sum(w*w*((m>0).astype(float)-h)**2))),
        away_win_mc_se_approx=float(np.sqrt(np.sum(w*w*((m<0).astype(float)-d)**2))))
def prepare(season,week):
    configure_cache(Path(".nfl_cache"));INPUT.mkdir(parents=True,exist_ok=True)
    ss=[];xs=[];ops=[];truth=[];audits=[]
    archived_family=pd.read_parquet(FAMILY)
    family=[archived_family.loc[archived_family.season.lt(season)]]
    for y in range(2020,season+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        s=s.loc[s.game_type.eq("REG")].copy();s["gameday"]=pd.to_datetime(s.gameday)
        if y==season:
            upcoming=s.loc[s.week.eq(week)].copy().sort_values(["gameday","gametime","game_id"])
            if upcoming.empty or upcoming.game_id.duplicated().any():raise ValueError("Invalid scheduled game cohort")
            cut=upcoming.gameday.min()
            if kickoff_utc(upcoming).isna().any() or not kickoff_utc(upcoming).gt(pd.Timestamp.now(tz="UTC")).all():raise ValueError("Some target-week games already started or kickoff unknown")
            if upcoming[["home_score","away_score"]].notna().any().any():raise ValueError("Target week contains outcomes")
            s=s.loc[s.week.lt(week)&s.gameday.lt(cut)]
        s=s.loc[s.home_score.notna()&s.away_score.notna()].copy()
        if y==season:
            raw=nfl.load_pbp([y]).select(list(dict.fromkeys(HALF_COLS+FAMILY_COLS))).to_pandas()
            z,_,audit=build(raw,s)
            f,_,fa=observed(raw,z,s)
            family.append(f);audits.append(dict(season=y,half=audit,family=fa))
        else:
            z=pd.read_parquet(ARCHIVE/f"half_intervals_{y}.parquet")
            if set(z.game_id)!=set(s.game_id):raise ValueError("Historical schedule/archive mismatch "+str(y))
        if set(z.game_id)!=set(s.game_id):raise ValueError("Incomplete historical intervals")
        xs.append(prepare_intervals(z,s));ops.append(opening_pairs(z,s))
        pts=z.groupby("game_id")[["home_points","away_points"]].sum().reset_index()
        truth.append(s[["game_id","season","week","gameday","home_team","away_team"]].merge(pts,on="game_id",validate="one_to_one"))
        print("SIM_PREP",y,len(s),len(z),flush=True)
    t=pd.concat(truth,ignore_index=True);x=pd.concat(xs,ignore_index=True);o=pd.concat(ops,ignore_index=True)
    gcols=["game_id","season","week","gameday","home_team","away_team"]
    h=pd.concat([t,upcoming[gcols]],ignore_index=True)
    h=h.merge(score_history(h),on="game_id",validate="one_to_one")
    cols=[c for c in h if c.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]
    tr=h.loc[h.season.between(season-3,season-1)]
    mod=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.)).fit(tr[cols],tr[["home_points","away_points"]])
    test=h.loc[h.game_id.isin(upcoming.game_id),gcols].copy()
    feats=h.loc[h.game_id.isin(upcoming.game_id),cols]
    pred=np.maximum(0,mod.predict(feats));test["anchor_home"]=pred[:,0];test["anchor_away"]=pred[:,1]
    test=test.merge(upcoming[["game_id","gametime"]],on="game_id",validate="one_to_one").sort_values(["gameday","gametime","game_id"]).reset_index(drop=True)
    train=prior(x,season,week,cut);op=prior(o,season,week,cut);op=op.loc[op.season.ge(season-1)]
    hist=prior(pd.concat(family,ignore_index=True),season,week,cut);hist=hist.loc[hist.source_drive_eligible&hist.start_state_valid&hist.clock_order_valid&hist.scrim.gt(0)]
    for name,z in (("intervals",train),("openings",op),("family",hist)):
        if z.empty or z.season.gt(season).any() or (z.season.eq(season)&z.week.ge(week)).any() or not z.gameday.lt(cut).all():raise ValueError("Invalid prior-only "+name)
        z.to_parquet(INPUT/(name+".parquet"),index=False)
    test.to_parquet(INPUT/"schedule.parquet",index=False)
    meta=dict(season=season,week=week,cutoff=cut.strftime("%Y-%m-%d"),generated_at_utc=datetime.now(timezone.utc).isoformat(),games=len(test),historical_current_games=int(t.season.eq(season).sum()),anchor_training_games=len(tr),donor_intervals=len(train),opening_pairs=len(op),family_intervals=len(hist),audits=audits,game_ids=test.game_id.tolist())
    (INPUT/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("SIM_INPUTS",json.dumps(meta),flush=True)

def simulate_shard(draws,shard,shards):
    if draws!=10000 or not 0<=shard<shards:raise ValueError("Expected 10000 paths and valid shard")
    meta=json.loads((INPUT/"manifest.json").read_text())
    train=pd.read_parquet(INPUT/"intervals.parquet");op=pd.read_parquet(INPUT/"openings.parquet")
    test=pd.read_parquet(INPUT/"schedule.parquet").iloc[shard::shards]
    openings=np.stack([op[[f"{k}_{h}" for k in OPEN]].to_numpy(float) for h in (1,2)],axis=1)
    recent=train.loc[train.season.ge(meta["season"]-1)]
    broad=Sampler(train);rec=Sampler(recent);profiles=scoring_profiles(recent)
    family=Profiles(pd.read_parquet(INPUT/"family.parquet"))
    dest=OUTPUT/f"shard_{shard}";dest.mkdir(parents=True,exist_ok=True)
    result=[]
    for row in test.itertuples(index=False):
        seed=int.from_bytes(hashlib.sha256(("PRIME-v1:"+row.game_id).encode()).digest()[:8],"little")
        rng=np.random.default_rng(seed);home,away=row.home_team,row.away_team
        ix=rng.integers(len(openings),size=draws)
        sampler=AdaptedSampler(broad,rec,matchup_theta(profiles,home,away))
        a=np.empty((draws,8));volume=np.empty((draws,4));chunks=[]
        # Bound memory and retain event histories for later player allocations.
        for start in range(0,draws,500):
            end=min(draws,start+500);events=[]
            for j in range(start,end):
                a[j],trace=record_path(sampler,openings[ix[j]],home,away,rng)
                events.extend((j-start,*e) for e in trace)
            e=pd.DataFrame(events,columns=EVENTS)
            q=family.probability(e,home,away)["context"]
            db=binom.ppf(rng.uniform(1e-9,1-1e-9,len(q)),e.snaps.to_numpy(float),np.clip(q,.01,.99)).astype(int)
            volume[start:end]=aggregate(e,end-start,db,home,away)
            e["dropbacks"]=db;e["designed_runs"]=e.snaps-db;e["draw"]+=start
            e["sequence"]=e.groupby("draw").cumcount();chunks.append(e)
        if not np.array_equal(volume[:,:2].sum(axis=1),a[:,4]) or not np.array_equal(volume[:,2:].sum(axis=1),a[:,5]):raise ValueError("Snap conservation")
        if not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.floor(a)).all():raise ValueError("Invalid path")
        scores=score_vector(a);target=np.array([row.anchor_home,row.anchor_away]);w=anchor_weights(scores,target)
        entry=dict(game_id=row.game_id,home_team=home,away_team=away,gameday=str(row.gameday.date()),gametime=row.gametime,draws=draws,seed=seed,anchor_home=float(target[0]),anchor_away=float(target[1]),acceptance=sampler.accepted/sampler.attempts,**score_summary(a,volume,w))
        entry["convergence"]=[]
        for n in (512,2500,5000,10000):
            q=anchor_weights(scores[:n],target)
            v=score_summary(a[:n],volume[:n],q)
            entry["convergence"].append(dict(n=n,home_score=v["home_score"],away_score=v["away_score"],home_reg_win=v["home_reg_win"],reg_tie=v["reg_tie"],ess=v["ess"]))
        # Raw 10k vs hybrid weighted distribution remains auditable.
        entry["unweighted"]=score_summary(a,volume,np.full(draws,1/draws))
        p=pd.DataFrame(np.column_stack([a,volume,scores,w]),columns=PATHS+VOLUME+["home_score","away_score","weight"])
        p["draw"]=np.arange(draws);p["opening_donor_index"]=ix
        for half in (1,2):
            for i,k in enumerate(OPEN):p[f"opening_{half}_{k}"]=openings[ix,half-1,i]
        p["game_id"]=row.game_id
        p.to_parquet(dest/(row.game_id+"_paths.parquet"),index=False)
        e=pd.concat(chunks,ignore_index=True);e["game_id"]=row.game_id;e.to_parquet(dest/(row.game_id+"_events.parquet"),index=False)
        result.append(entry);print("SIM_10K_GAME",json.dumps(entry),flush=True)
    (dest/"games.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
def combine(shards):
    meta=json.loads((INPUT/"manifest.json").read_text());rows=[]
    for shard in range(shards):
        dest=OUTPUT/f"shard_{shard}"
        rows.extend(json.loads((dest/"games.json").read_text()))
    if sorted(r["game_id"] for r in rows)!=sorted(meta["game_ids"]):raise ValueError("Missing or duplicated scheduled games")
    for r in rows:
        if r["draws"]!=10000 or not np.isclose(r["home_reg_win"]+r["away_reg_win"]+r["reg_tie"],1) or not 1<=r["ess"]<=10000.0001:raise ValueError("Invalid summary")
    rows.sort(key=lambda r:(r["gameday"],r["gametime"],r["game_id"]))
    result=dict(schema_version=1,method="Hybrid regulation interval simulation, recent scoring tilt and soft score anchor",draws_per_game=10000,**meta,results=rows,limitations=["Regulation only: ties are unresolved, not final-game probabilities. Source-defined candidate intervals are not official possessions or a play-by-play rule engine.","No current injuries, QB availability, weather, betting lines, or player stat allocation. Anchor uses prior regulation scoring history, not the independent website score model.","10,000 sampled paths are weighted; effective sample size can be lower. Approximate MC standard error and nested convergence are numerical stability diagnostics, not predictive accuracy or model uncertainty. Earlier seasons from audited archives; current season rebuilt from completed prior weeks.","Research snapshot only; no automatic production promotion."])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(rows).drop(columns=["convergence","unweighted"]).to_csv(OUTPUT/"forecasts.csv",index=False)
    print("SIM_10K_COMPLETE",json.dumps({"games":len(rows),"paths":sum(r["draws"] for r in rows),"minimum_ess":min(r["ess"] for r in rows),"historical_current_games":meta["historical_current_games"]}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["prepare","simulate","combine"]);p.add_argument("--season",type=int,default=2026);p.add_argument("--week",type=int,default=15);p.add_argument("--draws",type=int,default=10000);p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=4);a=p.parse_args()
    if a.mode=="prepare":prepare(a.season,a.week)
    elif a.mode=="simulate":simulate_shard(a.draws,a.shard,a.shards)
    else:combine(a.shards)
