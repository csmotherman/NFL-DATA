"""Opportunity ledgers: partition each football population exactly once.

Workload is not efficiency, and past appearance is not future availability.
Target-attributed attempts and untargeted/unknown attempts are distinct.
No synthetic zero exposure for players who did not appear in the source.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from football_roles import assign_qb
from data_join_audit import play_masks
from data_contract import normalize_teams
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","season","week","team","opponent_team"]
UNKNOWN="__UNATTRIBUTED__"
UNTARGETED="__NO_IDENTIFIED_TARGET__"
def opportunity_ledger(raw):
    p=normalize_teams(raw.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.team.notna()&p.opponent_team.notna()].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate plays")
    m=play_masks(p);qb,conflict=assign_qb(p)
    tables=[];audits=[]
    specs=[
        ("dropbacks",m["dropback"],qb,UNKNOWN),
        ("analytical_pass_attempts",m["pass_attempt"],p.receiver_player_id,UNTARGETED),
        ("identified_targets",m["target"],p.receiver_player_id,UNKNOWN),
        ("designed_rushes",m["designed_rush"],p.rusher_player_id,UNKNOWN),
    ]
    for role,mask,ids,sentinel in specs:
        a=p.loc[mask,KEY].copy()
        a["actor_id"]=ids.loc[mask].astype("string").fillna(sentinel)
        a["attributed"]=~a.actor_id.isin([UNKNOWN,UNTARGETED])
        a["observed_epa"]=pd.to_numeric(p.loc[mask,"epa"],errors="coerce").replace([np.inf,-np.inf],np.nan)
        t=a.groupby(KEY,observed=True).size().rename("team_opportunities").reset_index()
        g=a.groupby(KEY+["actor_id","attributed"],observed=True).agg(
            opportunities=("actor_id","size"),epa_observed=("observed_epa","count"),
            epa_sum=("observed_epa",lambda x:x.sum(min_count=1))).reset_index()
        g=g.merge(t,on=KEY,validate="many_to_one")
        g["share"]=g.opportunities/g.team_opportunities
        g["population"]=role
        check=g.groupby(KEY,observed=True).agg(n=("opportunities","sum"),den=("team_opportunities","first"),share=("share","sum"))
        if not check.n.eq(check.den).all() or not np.allclose(check.share,1):
            raise ValueError("Opportunity mass does not reconcile")
        audits.append({"population":role,"opportunities":len(a),"attributed":int(a.attributed.sum()),
                       "unattributed":int((~a.attributed).sum()),"team_games":len(t)})
        tables.append(g)
    return pd.concat(tables,ignore_index=True),audits

def previous_workload(ledger,schedule,window=8):
    """Retrospective next-game distribution benchmark using earlier team games.

    The candidate list is defined only by prior opportunities. Actors not in
    that list (including new arrivals) form an OTHER category at evaluation.
    Unknown stays separate. No actual current-game active roster is used.
    """
    z=ledger.merge(schedule[["game_id","gameday"]],on="game_id",validate="many_to_one")
    z["gameday"]=pd.to_datetime(z.gameday)
    rows=[]
    for (team,pop),g in z.groupby(["team","population"],sort=False):
        games=g[["game_id","season","week","gameday"]].drop_duplicates().sort_values(["gameday","game_id"])
        for r in games.itertuples(index=False):
            prior=games.loc[games.gameday.lt(r.gameday)&games.season.ge(r.season-1)&((games.season<r.season)|(games.season.eq(r.season)&games.week.lt(r.week)))]
            if len(prior)<3:continue
            actual=g.loc[g.game_id.eq(r.game_id)].set_index("actor_id").opportunities
            # Same prior-only support for both windows; no current-game identities.
            support=g.loc[g.game_id.isin(prior.tail(window).game_id),"actor_id"].unique().tolist()
            if pop=="analytical_pass_attempts" and UNTARGETED not in support:support.append(UNTARGETED)
            if pop in ("dropbacks","designed_rushes") and UNKNOWN not in support:support.append(UNKNOWN)
            ids=sorted(support);new=actual.loc[~actual.index.isin(ids)].sum()
            for w in (3,window):
                h=g.loc[g.game_id.isin(prior.tail(w).game_id)].groupby("actor_id").opportunities.sum()
                if h.empty:continue
                # Fixed OTHER mass avoids pretending new players are impossible.
                counts=h.reindex(ids,fill_value=0).to_numpy(float)+.5
                q=.95*counts/counts.sum()
                q=np.append(q,.05)
                y=np.append(actual.reindex(ids,fill_value=0).to_numpy(float),new)
                total=y.sum()
                if not total:continue
                rows.append({"season":int(r.season),"week":int(r.week),"game_id":r.game_id,"team":team,
                    "population":pop,"window":w,"opportunities":int(total),"other_actual_share":float(new/total),
                    "distribution_log_loss":float(-(y*np.log(q)).sum()/total),
                    "share_total_variation":float(.5*np.abs(y/total-q).sum())})
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2020);ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/player_opportunities");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    tables=[];schedules=[];reports=[]
    for y in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([y]).select(CORE).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)]
        g,r=opportunity_ledger(p);g.to_parquet(out/f"opportunities_{y}.parquet",index=False)
        tables.append(g);schedules.append(s);reports.append({"season":y,"populations":r})
        print("OPPORTUNITY_AUDIT",json.dumps(reports[-1]),flush=True)
    z=previous_workload(pd.concat(tables,ignore_index=True),pd.concat(schedules,ignore_index=True))
    z.to_parquet(out/"workload_backtest.parquet",index=False)
    result=z.groupby(["season","population","window"]).agg(team_games=("game_id","size"),mean_other_share=("other_actual_share","mean"),
       log_loss=("distribution_log_loss","mean"),share_total_variation=("share_total_variation","mean")).reset_index()
    result.to_csv(out/"workload_summary.csv",index=False)
    print("WORKLOAD_RESULTS",result.loc[result.season.ge(a.end-1)].to_json(orient="records"),flush=True)
    (out/"report.json").write_text(json.dumps({"audit":reports,"limitations":["Analytical populations exclude kneels, spikes and conversions; not official box-score targets or carries.","All attributed actors are included, not position-classified RBs/WRs only.","No target on a throwaway is not a missing receiver identity; no-identified-target category remains separate.","Previous-games workload estimates are not active lineup forecasts; new actors grouped as OTHER.","Fixed OTHER probability .05, per-candidate pseudocount .5 and windows are exploratory choices. Both windows use the same eight-game candidate support; evaluation coarsens new actors into OTHER and cannot measure named-player accuracy for those actors.","No causal player effect, no production promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
