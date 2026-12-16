"""Week 14 PPR forecast, frozen at the start of the week.
No Week 14 outcomes in training, candidates or feature computation.
Historical usage candidate cohort; current availability not verified.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import nflreadpy as nfl
from fantasy_matchup_research import prepare,teams,position_panel,earlier,predict,STATS,HIST,OWN,DEF,TACT,POS,KEY
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
YEAR=2026;WEEK=14
def context_rates(h,team,opp):
    # Match context_panel's denominator-preserving trailing eight-game definitions.
    a=h.loc[h.team.eq(team)].sort_values(["gameday","game_id"]).tail(8)
    b=h.loc[h.opponent_team.eq(opp)].sort_values(["gameday","game_id"]).tail(8)
    r={}
    for z,prefix in ((a,""),(b,"opp_def_")):
        for k in ("epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","sack_rate","is_motion_rate","shotgun_rate","no_huddle_rate"):
            den=z["denominator_"+k].sum()
            r[prefix+k+"_8"]=z["numerator_"+k].sum()/den if den>=10 else np.nan
        for k,n,d,threshold in (("snaps","regulation_snaps",None,2),("drives","scrimmage_drives",None,2),("neutral_clock","neutral_seconds","neutral_intervals",20)):
            den=z[d].sum() if d else len(z)
            r[prefix+k+"_8"]=z[n].sum()/den if den>=threshold else np.nan
    return r
def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/week14_ppr");out.mkdir(parents=True,exist_ok=True)
    ps=[];ts=[];names=[]
    for y in (2025,2026):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        s=s.loc[s.game_type.eq("REG")]
        if y==YEAR:
            upcoming=s.loc[s.week.eq(WEEK)&pd.to_datetime(s.gameday).ge(pd.Timestamp("2026-12-13"))].copy()
            cut=pd.to_datetime(s.loc[s.week.eq(WEEK),"gameday"]).min()
            s=s.loc[s.week.lt(WEEK)&pd.to_datetime(s.gameday).lt(cut)]
        s=s.loc[s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_player_stats([y],summary_level="week").to_pandas()
        namecol=next(k for k in ("player_display_name","player_name") if k in p)
        names.append(p.loc[p.game_id.isin(s.game_id),["player_id",namecol]].rename(columns={namecol:"name"}))
        ps.append(prepare(p,s));ts.append(teams(s))
    t=pd.concat(ts,ignore_index=True);p=pd.concat(ps,ignore_index=True)
    groups=position_panel(p,t)
    h=earlier(t,YEAR,WEEK,cut);hg=earlier(groups,YEAR,WEEK,cut)
    hp=p.merge(h[KEY+["gameday"]],on=KEY,validate="many_to_one")
    ctx=pd.read_parquet("reports/football_context/context_panel.parquet");ctx["gameday"]=pd.to_datetime(ctx.gameday);ctx=earlier(ctx,YEAR,WEEK,cut)
    tr=pd.read_parquet("reports/fantasy_matchup/panel.parquet")
    tr=tr.loc[(tr.season<YEAR)|((tr.season==YEAR)&tr.week.lt(WEEK))]
    posleague=hg.groupby("position").group_ppr.mean().to_dict();rows=[]
    for r in teams(upcoming).itertuples(index=False):
        gids=h.loc[h.team.eq(r.team)].sort_values(["gameday","game_id"]).tail(8).game_id.tolist()
        if len(gids)<3:continue
        a=hp.loc[hp.team.eq(r.team)&hp.game_id.isin(gids)]
        roster=a.sort_values(["gameday","game_id"]).drop_duplicates("player_id",keep="last")[["player_id","position"]]
        st3=a.loc[a.game_id.isin(gids[-3:])].groupby("player_id")[STATS].sum()/3
        st8=a.groupby("player_id")[STATS].sum()/len(gids)
        cv=context_rates(ctx,r.team,r.opponent_team)
        for q in roster.itertuples(index=False):
            v3=st3.loc[q.player_id] if q.player_id in st3.index else pd.Series(0.,index=STATS)
            v8=st8.loc[q.player_id]
            usage=v3.attempts if q.position=="QB" else v3.targets+v3.carries
            threshold={"QB":15,"RB":7,"WR":4,"TE":3}[q.position]
            if usage<threshold:continue
            z=hg.loc[hg.opponent_team.eq(r.opponent_team)&hg.position.eq(q.position)].sort_values(["gameday","game_id"]).tail(8)
            v=z.group_residual.dropna()
            row=dict(game_id=r.game_id,team=r.team,opponent_team=r.opponent_team,home=r.home,player_id=q.player_id,position=q.position,raw_dvp=float((z.group_ppr.sum()+4*posleague[q.position])/(len(z)+4)),adjusted_dvp=float(v.sum()/(len(v)+4)),**cv)
            row.update({k+"_3":float(v3[k]) for k in STATS});row.update({k+"_8":float(v8[k]) for k in STATS});rows.append(row)
    x=pd.DataFrame(rows)
    n=pd.concat(names,ignore_index=True).dropna().drop_duplicates("player_id",keep="last")
    x=x.merge(n,on="player_id",how="left",validate="many_to_one")
    usage=[k for k in HIST if k.startswith(("targets_","carries_","attempts_"))]
    env=["home"]+HIST+OWN
    models={"QB":env+["adjusted_dvp"],"RB":HIST,"WR":env+["raw_dvp"],"TE":usage}
    results=[]
    for pos,g in x.groupby("position"):
        a=g.copy();train=tr.loc[tr.position.eq(pos)]
        a["ppr"]=predict(train,a,models[pos]);a["neutral_ppr"]=predict(train,a,env if pos in ("QB","WR") else models[pos])
        a["matchup_delta"]=a.ppr-a.neutral_ppr
        a=a.sort_values("ppr",ascending=False);results.append(a)
        cols=["name","team","opponent_team","ppr","matchup_delta","targets_3","carries_3","attempts_3","fantasy_points_ppr_3"]
        print("WEEK14_PPR_"+pos,a[cols].to_json(orient="records"),flush=True)
    z=pd.concat(results,ignore_index=True);z.to_csv(out/"projections.csv",index=False)
    (out/"method.json").write_text(json.dumps({"cutoff":str(cut),"week":WEEK,"players":len(z),"models":models,"limitations":["Prior-only week-start forecast, not current injury-adjusted. Candidate cohort based on prior workload; new starters may be absent. Missing player row historically zero recorded team production. No confirmed active status.","Models selected retrospectively from prior results; not independent prospective evidence. Direct PPR forecasts, not integrated touchdown or full player game paths."]},indent=2))
    print("WEEK14_PPR_COUNT",len(z),flush=True)
if __name__=="__main__":main()
