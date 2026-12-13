"""Joint observed drive-start interval research, NOT a game simulator.

Candidate drive starts need not represent every actual possession. Preserve
intervening scoring and kickoff/return events rather than assuming alternation.
Evaluate only clean same-half next-candidate intervals, reporting exclusions.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from drive_outcome_research import prepare,COLS
from football_drive_audit import scoring_ledger
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

STATE=["field_bucket","lead_bucket","clock_bucket"]
VECTOR=["points_for","points_against","elapsed_to_next","next_start_field","same_offense","snaps"]
SCALE=np.array([7.,7.,180.,50.,1.,6.])

def intervals(raw,schedule):
    x,audit=prepare(raw,schedule)
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    p=scoring_ledger(p).sort_values(["game_id","play_id"])
    # Cumulative score before each source record, never sum repeated totals.
    for side in ("home","away"):
        d=p[side+"_delta"].fillna(0)
        p[side+"_before"]=d.groupby(p.game_id).cumsum()-d
    p["scoring_outside_candidate"]=p.scoring_event&~p.fixed_drive.notna()
    x=x.merge(p[["game_id","play_id","home_before","away_before","home_team","away_team"]].rename(columns={"play_id":"start_play_id"}),on=["game_id","start_play_id"],validate="one_to_one")
    x=x.sort_values(["game_id","start_play_id"]).reset_index(drop=True)
    # Use normalized schedule team labels for orientation, as prepare normalizes team.
    teams=schedule[["game_id","home_team","away_team"]].rename(columns={"home_team":"sched_home","away_team":"sched_away"})
    x=x.merge(teams,on="game_id",validate="many_to_one")
    if not (x.start_team.eq(x.sched_home)|x.start_team.eq(x.sched_away)).all():raise ValueError("Unknown start team")
    for side in ("home","away"):
        x["next_"+side+"_before"]=x.groupby("game_id")[side+"_before"].shift(-1)
        x[side+"_interval_points"]=x["next_"+side+"_before"]-x[side+"_before"]
    home=x.start_team.eq(x.sched_home)
    x["points_for"]=x.home_interval_points.where(home,x.away_interval_points)
    x["points_against"]=x.away_interval_points.where(home,x.home_interval_points)
    x["same_offense"]=x.start_team.eq(x.next_start_team).astype(float)
    # Candidate sequence can skip plays/possessions. Detect distinct intervening
    # fixed-drive IDs and scoring outside the current candidate ID.
    outside=[];skipped=[]
    lookup={g:v for g,v in p.groupby("game_id",sort=False)}
    for r in x.itertuples(index=False):
        if pd.isna(r.next_start_play_id):
            outside.append(0);skipped.append(0);continue
        g=lookup[r.game_id]
        z=g.loc[g.play_id.ge(r.start_play_id)&g.play_id.lt(r.next_start_play_id)]
        other=z.fixed_drive.notna()&z.fixed_drive.ne(r.fixed_drive)
        outside.append(int((z.scoring_event&(other|z.fixed_drive.isna())).sum()))
        skipped.append(int(z.loc[other,"fixed_drive"].nunique()))
    x["outside_candidate_scoring_events"]=outside;x["intervening_other_drive_ids"]=skipped
    x["joint_eligible"]=x.transition_eligible&x.next_start_field.between(1,100)&x.points_for.ge(0)&x.points_against.ge(0)&x[VECTOR].notna().all(axis=1)
    # Independent validation of cumulative score vs source pre-snap scoreboard.
    start_for=x.home_before.where(home,x.away_before)
    start_against=x.away_before.where(home,x.home_before)
    x["start_score_reconciled"]=start_for.eq(x.posteam_score)&start_against.eq(x.defteam_score)
    x["joint_eligible"] &= x.start_score_reconciled & x.groupby("game_id").start_score_reconciled.shift(-1).eq(True)
    z=x.loc[x.joint_eligible]
    report={"candidate_starts":len(x),"eligible":len(z),"start_score_mismatch":int((~x.start_score_reconciled).sum()),
        "same_offense":int(z.same_offense.sum()),"intervals_with_other_drive_ids":int(z.intervening_other_drive_ids.gt(0).sum()),
        "intervals_with_outside_scoring":int(z.outside_candidate_scoring_events.gt(0).sum()),
        "intervals_both_teams_score":int((z.points_for.gt(0)&z.points_against.gt(0)).sum()),
        "zero_elapsed_intervals":int(z.elapsed_to_next.eq(0).sum()),
        "excluded_half_or_terminal_or_other":int((~x.joint_eligible).sum())}
    return x,report

def samples(train,test,rng,n=64):
    """Contextual empirical donor sampling with hierarchical smoothing."""
    vals=train[VECTOR].to_numpy(float)
    field=train.groupby(["field_bucket"],observed=True).indices
    context=train.groupby(STATE,observed=True).indices
    result=np.empty((len(test),n,len(VECTOR)))
    for i,row in enumerate(test[STATE].itertuples(index=False,name=None)):
        f=field.get(row[0],np.array([],dtype=int))
        c=context.get(row,np.array([],dtype=int))
        # Mixture: full context first, then field, then unconditional.
        idx=rng.integers(0,len(train),size=n)
        if len(f):
            m=rng.random(n)<len(f)/(len(f)+100)
            idx[m]=rng.choice(f,size=int(m.sum()))
        if len(c):
            m=rng.random(n)<len(c)/(len(c)+80)
            idx[m]=rng.choice(c,size=int(m.sum()))
        result[i]=vals[idx]
    return result

def independent(draws,rng):
    # Preserve each finite-sample marginal exactly while destroying covariance.
    q=draws.copy()
    for k in range(q.shape[2]):
        perm=np.argsort(rng.random(q.shape[:2]),axis=1)
        q[:,:,k]=np.take_along_axis(q[:,:,k],perm,axis=1)
    return q

def scores(draws,actual,rng):
    d=draws/SCALE;y=actual/SCALE
    # Monte Carlo energy score: all unordered draw pairs, no diagonal bias.
    n=d.shape[1]
    obs=np.linalg.norm(d-y[:,None,:],axis=2).mean(axis=1)
    pair=np.zeros(len(d))
    for i in range(n-1):
        pair+=np.linalg.norm(d[:,i,None,:]-d[:,i+1:,:],axis=2).sum(axis=1)
    energy=obs-pair/(n*(n-1))
    # Complementary dependence-sensitive Brier targets. Definitions fixed.
    def events(a):
        return np.stack([(a[...,0]>0)&(a[...,2]>=180),
                         (a[...,0]==0)&(a[...,4]==0)&(a[...,3]>=80),
                         (a[...,1]>0)&(a[...,2]<=60),
                         (a[...,0]>0)&(a[...,4]==1)],axis=-1)
    p=events(draws).mean(axis=1);truth=events(actual)
    return energy,np.square(p-truth).mean(axis=1),p,truth

def evaluate(x):
    x=x.loc[x.joint_eligible].copy();rows=[]
    for year in sorted(x.season.unique()):
        if year<2023:continue
        tr=x.loc[x.season.between(year-3,year-1)].reset_index(drop=True)
        te=x.loc[x.season.eq(year)].reset_index(drop=True)
        if len(tr)<1000 or te.empty:continue
        rng=np.random.default_rng(42+int(year))
        # Batch to bound memory; actual test outcome never enters donor sampling.
        for start in range(0,len(te),256):
            t=te.iloc[start:start+256];y=t[VECTOR].to_numpy(float)
            d=samples(tr,t,rng)
            for name,draws in (("joint",d),("independent_marginals",independent(d,rng))):
                es,bs,p,truth=scores(draws,y,rng)
                z=t[["game_id","season","week","fixed_drive"]].copy()
                z["variant"]=name;z["energy"]=es;z["compound_brier"]=bs
                for i in range(p.shape[1]):
                    z[f"event_{i}_prob"]=p[:,i];z[f"event_{i}_actual"]=truth[:,i]
                rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summary(loss):
    rng=np.random.default_rng(42);out=[]
    for year,g in loss.groupby("season"):
        for metric in ("energy","compound_brier"):
            a=g.groupby(["game_id","variant"])[metric].agg(["sum","count"]).unstack("variant")
            n=a["count"]["joint"].to_numpy()
            if not np.array_equal(n,a["count"]["independent_marginals"].to_numpy()):raise ValueError("Unmatched intervals")
            d=(a["sum"]["joint"]-a["sum"]["independent_marginals"]).to_numpy()
            ix=rng.integers(0,len(n),size=(1000,len(n)));boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
            out.append({"season":int(year),"metric":metric,"intervals":int(n.sum()),"games":len(n),
                        "joint":float(a["sum"]["joint"].sum()/n.sum()),"independent":float(a["sum"]["independent_marginals"].sum()/n.sum()),
                        "delta":float(d.sum()/n.sum()),"game_bootstrap_95":[float(v) for v in np.quantile(boot,[.025,.975])]})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2020);ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/joint_interval");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);frames=[];audits=[]
    for year in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(COLS).to_pandas()
        x,r=intervals(p,s);r["season"]=year;frames.append(x);audits.append(r)
        x.to_parquet(out/f"intervals_{year}.parquet",index=False)
        print("JOINT_INTERVAL_AUDIT",json.dumps(r),flush=True)
    loss=evaluate(pd.concat(frames,ignore_index=True));r=summary(loss)
    loss.to_parquet(out/"paired_losses.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"audits":audits,"results":r,"vector":VECTOR,"scale":SCALE.tolist(),"limitations":["Observed candidate-start intervals, not necessarily adjacent true possessions. Scores include intervening special teams/defense events; snaps describe current candidate only.","Same-half eligible intervals only; terminal/half/overtime/quarantined transitions excluded. Cannot simulate complete games from this sample.","Actual drive-start state is conditional information, not pregame input. Earlier three seasons only.","Joint empirical donors vs permuted identical sample marginals, 64 draws; Monte Carlo noise and fixed scaling/strata choices. No team/player adjustments in this experiment.","Game bootstrap does not account for repeated model selection or temporal dependence. No production promotion."]},indent=2)+"\n")
    print("JOINT_INTERVAL_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
