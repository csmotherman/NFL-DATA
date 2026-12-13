"""Timestamp-qualified injury workload redistribution, research only.

Known-out means a retained injury report with OUT before cutoff, not
confirmed inactives. Retrospective zero usage is not an injury label.
Compare all variants on the same prior-only support and same team-games.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams,kickoff_utc
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from player_opportunity_research import UNKNOWN,UNTARGETED
from qb_availability_research import prepare_injuries

OTHER="__OTHER__"
EPS=.001

def known_out(inj,team,week,cutoff):
    if pd.isna(cutoff):return set()
    z=inj.loc[inj.team.eq(team)&inj.week.eq(week)&inj.date_modified.le(cutoff)]
    if "season_type" in z:z=z.loc[z.season_type.eq("REG")]
    if z.empty:return set()
    # Arrow-backed string aggregations can coerce Python sets into strings.
    # Compare plain Python scalar records, preserving unknown/conflicting updates.
    latest={}
    for player,dt,status in z[["gsis_id","date_modified","report_status"]].itertuples(index=False,name=None):
        if pd.isna(player) or pd.isna(dt):continue
        player=str(player)
        status="UNKNOWN" if pd.isna(status) else str(status)
        if player not in latest or dt>latest[player][0]:
            latest[player]=(dt,{status})
        elif dt==latest[player][0]:
            latest[player][1].add(status)
    return {player for player,(_,values) in latest.items() if values=={"OUT"}}

def distribution(counts,ids):
    c=counts.reindex(ids,fill_value=0).to_numpy(float)+.5
    return np.append(.95*c/c.sum(),.05)

def redistribute(p,removed):
    q=p.copy()
    if not removed.any():return q
    q[removed]*=EPS
    return q/q.sum()

def historical_alternative(h,ids,removed):
    # Earlier games in which excluded actors received no opportunities.
    # This is a usage scenario, not evidence that those players were injured.
    absent=[a for a,m in zip(ids,removed[:-1]) if m]
    if not absent:return None,0
    games=h.game_id.unique()
    used=set(h.loc[h.actor_id.isin(absent)&h.opportunities.gt(0),"game_id"])
    good=[g for g in games if g not in used]
    if not good:return None,0
    z=h.loc[h.game_id.isin(good)].groupby("actor_id").opportunities.sum()
    return redistribute(distribution(z,ids),removed),len(good)

def evaluate(ledger,schedule,inj):
    s=schedule.copy();s["kickoff"]=kickoff_utc(s);s["gameday"]=pd.to_datetime(s.gameday)
    z=ledger.merge(s[["game_id","gameday","kickoff"]],on="game_id",validate="many_to_one")
    supported=set(inj.season.unique())
    rows=[]
    for (team,pop),g in z.groupby(["team","population"],sort=False):
        if pop not in ("identified_targets","designed_rushes","dropbacks"):continue
        games=g[["game_id","season","week","gameday","kickoff"]].drop_duplicates().sort_values(["gameday","game_id"])
        for r in games.itertuples(index=False):
            prior=games.loc[games.gameday.lt(r.gameday)&games.season.ge(r.season-1)&((games.season<r.season)|(games.season.eq(r.season)&games.week.lt(r.week)))]
            if r.season not in supported or len(prior)<3 or pd.isna(r.kickoff):continue
            h=g.loc[g.game_id.isin(prior.tail(8).game_id)]
            ids=sorted(h.actor_id.unique())
            if pop in ("dropbacks","designed_rushes") and UNKNOWN not in ids:ids.append(UNKNOWN)
            h3=h.loc[h.game_id.isin(prior.tail(3).game_id)]
            counts=h3.groupby("actor_id").opportunities.sum()
            base=distribution(counts,ids)
            out=known_out(inj.loc[inj.season.eq(r.season)],team,r.week,r.kickoff-pd.Timedelta(hours=1))
            removed=np.array([a in out for a in ids]+[False])
            out_mass=float(base[removed].sum())
            simple=redistribute(base,removed)
            alt,n=historical_alternative(h,ids,removed)
            # Blend sparse earlier role-change examples conservatively.
            w=n/(n+4.)
            hybrid=(1-w)*simple+w*alt if alt is not None else simple
            actual=g.loc[g.game_id.eq(r.game_id)].groupby("actor_id").opportunities.sum()
            y=np.append(actual.reindex(ids,fill_value=0).to_numpy(float),actual.loc[~actual.index.isin(ids)].sum())
            if not y.sum():continue
            y/=y.sum()
            for variant,q in (("prior3",base),("known_out_renormalized",simple),("known_out_role_history",hybrid)):
                if not np.isclose(q.sum(),1.) or (q<=0).any():raise ValueError("Invalid probability")
                rows.append({"season":int(r.season),"game_id":r.game_id,"team":team,"population":pop,
                    "variant":variant,"known_out_mass":out_mass,"out_actual_share":float(y[removed].sum()),
                    "role_history_games":n,"log_loss":float(-(y*np.log(q)).sum()),"tv":float(.5*np.abs(y-q).sum())})
    return pd.DataFrame(rows)

def summarize(z):
    rows=[]
    for group,x in (("all",z),("meaningful_known_out",z.loc[z.known_out_mass.ge(.10)])):
        for (year,pop,var),g in x.groupby(["season","population","variant"]):
            rows.append({"season":int(year),"population":pop,"variant":var,"sample":group,"team_games":len(g),
                         "log_loss":float(g.log_loss.mean()),"tv":float(g.tv.mean()),
                         "mean_removed_share":float(g.known_out_mass.mean()),"actual_out_share":float(g.out_actual_share.mean())})
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("--end",type=int,required=True);a.add_argument("--ledger-dir",default="reports/player_opportunities");a.add_argument("--output-dir",default="reports/injury_workload");a=a.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[];sched=[];inj=[];coverage=[]
    for year in range(2020,a.end+1):
        frames.append(pd.read_parquet(Path(a.ledger_dir)/f"opportunities_{year}.parquet"))
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        sched.append(s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()])
        raw=None
        try:
            raw=nfl.load_injuries([year]).to_pandas();i=prepare_injuries(raw);inj.append(i)
            coverage.append({"season":year,"raw":len(raw),"timestamped":len(i)})
        except Exception as e:coverage.append({"season":year,"status":"timestamped_injury_data_unavailable","error":str(e)[:200],"observed_columns":list(raw.columns) if raw is not None else []})
    if not inj:raise RuntimeError("No timestamp-qualified injury data")
    z=evaluate(pd.concat(frames,ignore_index=True),pd.concat(sched,ignore_index=True),pd.concat(inj,ignore_index=True))
    z.to_parquet(out/"paired_workload_losses.parquet",index=False)
    r=summarize(z);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    print("INJURY_COVERAGE",json.dumps(coverage),flush=True)
    print("INJURY_WORKLOAD",json.dumps(r),flush=True)
    (out/"report.json").write_text(json.dumps({"coverage":coverage,"results":r,"limitations":["Retained OUT report before kickoff is a timestamp-qualified observation, not a confirmed inactive list or historical publication archive.","Seasons without timestamp-qualified injury rows are excluded from evaluation; missing individual report is not healthy. No actual future participating player enters candidate support.","Prior eight-game support, prior three-game usage, fixed OTHER mass .05 and .5 pseudocount. Role alternative uses earlier zero-usage games, not proved injury absence.","Downweighted OUT actors retain tiny probability to handle source conflicts. Meaningful subgroup selected by pregame predicted removed share >=10%.","No player position/roster availability claims; coarsened OTHER hides new-player identity. No production or betting promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
