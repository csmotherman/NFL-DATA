"""Complete regulation-half interval ledger and terminal-event validation.

Candidate starts are source-defined legal-snap starts, NOT necessarily all true
possessions. Partition actual scoring events into opening, continuation and
terminal intervals without skipping quarantined candidates. Overtime scoring is
accounted for separately, not modeled. This is not a complete game simulator.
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

CLOCK_BINS=[-1,30,60,120,180,300,600,900,1800]
STATE=["fine_clock","field_bucket","lead_bucket"]

def partition_half(plays,starts,game_id,half):
    """Half-open play-ID intervals [start,next_start); terminal ends at half.

    The opening interval starts before the first source record; its elapsed
    clock is 1800 minus first candidate clock. Half clock accounting is by
    construction, not independent validation of the source clock.
    """
    p=plays.sort_values("play_id")
    s=starts.sort_values("start_play_id")
    ids=p.play_id.to_numpy()
    indices=np.searchsorted(ids,s.start_play_id.to_numpy())
    if len(indices) and (np.any(indices>=len(ids)) or not np.array_equal(ids[indices],s.start_play_id.to_numpy())):
        raise ValueError("Candidate starts missing in half")
    cumulative=np.vstack([np.zeros((1,2)),np.cumsum(p[["home_delta","away_delta"]].fillna(0).to_numpy(float),axis=0)])
    boundaries=np.r_[0,indices,len(p)]
    points=np.diff(cumulative[boundaries],axis=0)
    clocks=np.r_[1800.,s.half_clock.to_numpy(dtype=float,na_value=np.nan),0.]
    result=[]
    candidates=list(s.itertuples(index=False))
    for i,(a,b) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        prior=candidates[i-1] if i else None
        nxt=candidates[i] if i<len(candidates) else None
        kind="opening" if i==0 else "terminal" if nxt is None else "continuation"
        elapsed=float(clocks[i]-clocks[i+1])
        r={"game_id":game_id,"half":half,"kind":kind,"start_play_id":prior.start_play_id if prior else np.nan,
           "next_start_play_id":nxt.start_play_id if nxt else np.nan,
           "start_clock":float(clocks[i]),"end_clock":float(clocks[i+1]),"elapsed":elapsed,
           "clock_order_valid":bool(np.isfinite(elapsed) and 0<=clocks[i+1]<=clocks[i]<=1800),
           "home_points":float(points[i,0]),"away_points":float(points[i,1]),
           "records":int(b-a),"start_team":prior.start_team if prior else None,
           "next_team":nxt.start_team if nxt else None,
           "next_field":nxt.start_field if nxt else np.nan,
           "start_field":prior.start_field if prior else np.nan,
           "field_bucket":prior.field_bucket if prior else None,
           "lead_bucket":prior.lead_bucket if prior else None,
           "start_lead":prior.start_lead if prior else np.nan,
           "snaps":prior.snaps if prior else np.nan,
           "start_state_valid":bool(prior.valid_start and prior.start_score_reconciled) if prior else False,
           "source_drive_eligible":bool(prior.research_eligible) if prior else False,
           "no_candidate_half":not bool(candidates)}
        if prior:
            home=prior.start_team==prior.sched_home
            r["points_for"]=r["home_points"] if home else r["away_points"]
            r["points_against"]=r["away_points"] if home else r["home_points"]
        else:r["points_for"]=r["points_against"]=np.nan
        result.append(r)
    z=pd.DataFrame(result)
    if not np.allclose(z[["home_points","away_points"]].sum(),cumulative[-1]):raise ValueError("Half score partition mismatch")
    if int(z.records.sum())!=len(p):raise ValueError("Half record partition mismatch")
    if z.clock_order_valid.all() and not np.isclose(z.elapsed.sum(),1800):raise ValueError("Half clock partition mismatch")
    return z

def build(raw,schedule):
    x,audit=prepare(raw,schedule)
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    p=scoring_ledger(p).sort_values(["game_id","play_id"])
    q=pd.to_numeric(p.qtr,errors="coerce")
    p["half_id"]=np.select([v.fillna(False).to_numpy(dtype=bool) for v in (q.between(1,2),q.between(3,4),q.ge(5))],[1,2,3],default=0)
    if (p.scoring_event&p.half_id.eq(0)).any():raise ValueError("Unassigned scoring event quarter")
    for side in ("home","away"):
        d=p[side+"_delta"].fillna(0)
        p[side+"_before"]=d.groupby(p.game_id).cumsum()-d
    x=x.merge(p[["game_id","play_id","home_before","away_before"]].rename(columns={"play_id":"start_play_id"}),on=["game_id","start_play_id"],validate="one_to_one")
    x=x.merge(schedule[["game_id","home_team","away_team"]].rename(columns={"home_team":"sched_home","away_team":"sched_away"}),on="game_id",validate="many_to_one")
    home=x.start_team.eq(x.sched_home)
    x["start_score_reconciled"]=x.home_before.where(home,x.away_before).eq(x.posteam_score)&x.away_before.where(home,x.home_before).eq(x.defteam_score)
    x["valid_start"]=x.valid_start.fillna(False)
    x["start_score_reconciled"]=x.start_score_reconciled.fillna(False)
    p_groups={k:g for k,g in p.groupby(["game_id","half_id"],sort=False)}
    x_groups={k:g for k,g in x.loc[x.start_qtr.between(1,4)].groupby(["game_id","half"],sort=False)}
    empty_p=p.iloc[:0];empty_x=x.iloc[:0]
    frames=[]
    for game in schedule.itertuples(index=False):
        for half in (1,2):
            z=partition_half(p_groups.get((game.game_id,half),empty_p),x_groups.get((game.game_id,half),empty_x),game.game_id,half)
            z["season"]=game.season;z["week"]=game.week;frames.append(z)
    z=pd.concat(frames,ignore_index=True)
    totals=z.groupby("game_id")[["home_points","away_points"]].sum()
    overtime=p.loc[p.half_id.eq(3)].groupby("game_id")[["home_delta","away_delta"]].sum().rename(columns={"home_delta":"ot_home","away_delta":"ot_away"})
    totals=totals.join(overtime).fillna(0).reset_index().merge(schedule[["game_id","home_score","away_score"]],on="game_id",validate="one_to_one")
    if not (totals.home_points.add(totals.ot_home).eq(totals.home_score)&totals.away_points.add(totals.ot_away).eq(totals.away_score)).all():
        raise ValueError("Regulation + overtime scoring does not reconcile")
    z["terminal"]=z.kind.eq("terminal").astype(float)
    z["fine_clock"]=pd.cut(z.start_clock,CLOCK_BINS,include_lowest=True).astype("string")
    z["terminal_test_eligible"]=z.kind.ne("opening")&z.start_state_valid&z.fine_clock.notna()&z.field_bucket.notna()&z.lead_bucket.notna()
    opening=z.loc[z.kind.eq("opening")];terminal=z.loc[z.kind.eq("terminal")]
    cont=z.loc[z.kind.eq("continuation")]
    report={"games":len(schedule),"halves":len(opening),"intervals":len(z),"opening":len(opening),"terminal":len(terminal),"continuation":len(cont),
            "candidate_starts":len(x),"regulation_candidate_starts":int(x.start_qtr.between(1,4).sum()),
            "unclassified_candidate_starts":int(x.start_qtr.isna().sum()),
            "no_candidate_halves":int(opening.no_candidate_half.sum()),"clock_order_invalid":int((~z.clock_order_valid).sum()),
            "start_score_mismatch":int((~x.start_score_reconciled).sum()),"terminal_test_eligible":int(z.terminal_test_eligible.sum()),
            "opening_scoring_intervals":int((opening.home_points+opening.away_points).gt(0).sum()),
            "terminal_scoring_intervals":int((terminal.home_points+terminal.away_points).gt(0).sum()),
            "opening_points":float((opening.home_points+opening.away_points).sum()),
            "terminal_points":float((terminal.home_points+terminal.away_points).sum()),
            "regulation_points":float((z.home_points+z.away_points).sum()),
            "overtime_points":float((totals.ot_home+totals.ot_away).sum())}
    if report["terminal"]+report["continuation"]!=report["regulation_candidate_starts"]:raise ValueError("Candidate partition mismatch")
    return z,totals,report

def terminal_probs(train,test):
    prior=np.full(len(test),(train.terminal.sum()+1)/(len(train)+2))
    def update(keys,base,strength):
        a=train.groupby(keys,observed=True).terminal.agg(["sum","count"]).reset_index()
        m=test[keys].merge(a,on=keys,how="left",sort=False,validate="many_to_one")
        return (m["sum"].fillna(0).to_numpy()+strength*base)/(m["count"].fillna(0).to_numpy()+strength)
    clock=update(["fine_clock"],prior,50.)
    context=update(STATE,clock,80.)
    return {"league":prior,"clock":clock,"clock_context":context}

def evaluate(z):
    x=z.loc[z.terminal_test_eligible].copy();rows=[]
    for year in sorted(x.season.unique()):
        if year<2023:continue
        tr=x.loc[x.season.between(year-3,year-1)];te=x.loc[x.season.eq(year)]
        if len(tr)<1000 or te.empty:continue
        y=te.terminal.to_numpy(float)
        for name,p in terminal_probs(tr,te).items():
            p=np.clip(p,.0001,.9999)
            a=te[["game_id","season","half","start_play_id","fine_clock","terminal"]].copy()
            a["variant"]=name;a["prob"]=p;a["log_loss"]=-(y*np.log(p)+(1-y)*np.log(1-p));a["brier"]=(y-p)**2
            rows.append(a)
    return pd.concat(rows,ignore_index=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2020);ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/half_boundary");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);frames=[];audits=[]
    for year in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(COLS).to_pandas()
        z,totals,r=build(p,s);r["season"]=year;audits.append(r);frames.append(z)
        z.to_parquet(out/f"half_intervals_{year}.parquet",index=False);totals.to_csv(out/f"score_partition_{year}.csv",index=False)
        print("HALF_BOUNDARY_AUDIT",json.dumps(r),flush=True)
    z=pd.concat(frames,ignore_index=True);loss=evaluate(z);loss.to_parquet(out/"terminal_predictions.parquet",index=False)
    summary=loss.groupby(["season","variant"]).agg(n=("terminal","size"),log_loss=("log_loss","mean"),brier=("brier","mean"),actual=("terminal","mean"),pred=("prob","mean")).reset_index()
    calibration=loss.groupby(["season","variant","fine_clock"],observed=True).agg(n=("terminal","size"),actual=("terminal","mean"),pred=("prob","mean")).reset_index()
    summary.to_csv(out/"terminal_comparison.csv",index=False);calibration.to_csv(out/"terminal_calibration.csv",index=False)
    terminal=z.loc[z.kind.eq("terminal")].groupby(["season","fine_clock","points_for","points_against"],observed=True).size().rename("n").reset_index()
    terminal.to_csv(out/"terminal_score_distribution.csv",index=False)
    opening=z.loc[z.kind.eq("opening")].groupby(["season","half"]).agg(n=("game_id","size"),mean_elapsed=("elapsed","mean"),mean_next_field=("next_field","mean"),points_home=("home_points","sum"),points_away=("away_points","sum")).reset_index()
    opening.to_csv(out/"opening_summary.csv",index=False)
    print("TERMINAL_RESULTS",summary.to_json(orient="records"),flush=True)
    (out/"report.json").write_text(json.dumps({"audits":audits,"terminal_results":json.loads(summary.to_json(orient="records")),"limitations":["Source candidate starts, not official possession sequence. Opening/terminal intervals account for scoring with no further candidate; overtime points separately reconciled, not modeled.","All records with regulation quarters partitioned; scoring events require classified quarter. Elapsed half clock sums by construction; negative/reversed clocks flagged, not repaired.","Terminal means no subsequent candidate within that half, not necessarily an offensive drive ending with the source label End of half.","Actual start state is conditional input; terminal outcome never a predictor. Source revisions not historically archived. No team effects or simulation yet."]},indent=2)+"\n")
if __name__=="__main__":main()
