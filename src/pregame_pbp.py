"""Pregame opponent-adjusted PBP features; weekly snapshots use prior games only."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

COMPONENTS=("all","dropback","designed_run")
ROLL_COMPONENTS=("all","dropback","designed_run","early_down","competitive","redzone")
KEY=["game_id","season","week","team","opponent_team"]

def join_play_features(team_games, pbp):
    """Require all team-games to have matching PBP before training."""
    if pbp.duplicated(KEY).any():
        raise ValueError("Duplicate PBP team-game key")
    extra=[c for c in pbp if c not in KEY]
    merged=team_games.merge(pbp[KEY+extra],on=KEY,how="left",validate="one_to_one",indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Missing historical PBP team-game coverage")
    merged=merged.drop(columns="_merge")
    # Opponent metrics refer to the other team's actual offensive plays.
    opp=pbp[["game_id","team"]+extra].rename(columns={"team":"opponent_team",**{c:"opp_"+c for c in extra}})
    return merged.merge(opp,on=["game_id","opponent_team"],how="left",validate="one_to_one")

def rate_specs():
    out={}
    for prefix in ("","opp_"):
        for component in ROLL_COMPONENTS:
            for metric in ("epa_per_play","success_rate","explosive_rate"):
                out[f"{prefix}{component}_{metric}"]=f"{prefix}{component}_plays"
    return out

def adjusted_snapshot(pbp,teams,season,week):
    # Historical prior-season data gets downweighted; recent current-season
    # evidence dominates as the schedule progresses. No current-week outcomes.
    history=pbp.loc[((pbp.season==season)&(pbp.week<week))|(pbp.season==season-1)]
    index={t:i for i,t in enumerate(teams)}
    result=pd.DataFrame({"team":teams})
    for comp in COMPONENTS:
        a=history.loc[history.team.isin(teams)&history.opponent_team.isin(teams)&history[f"{comp}_plays"].gt(0)].copy()
        if a.empty:
            result[f"adj_{comp}_off"]=np.nan
            result[f"adj_{comp}_def"]=np.nan
            continue
        n=len(teams); X=np.zeros((len(a),2*n))
        X[np.arange(len(a)),a.team.map(index).to_numpy(dtype=int)]=1
        X[np.arange(len(a)),n+a.opponent_team.map(index).to_numpy(dtype=int)]=1
        weight=a[f"{comp}_plays"].to_numpy(dtype=float)*np.where(a.season.eq(season),1.,.20)
        y=a[f"{comp}_epa_per_play"].to_numpy(dtype=float)
        avg=np.average(y,weights=weight)
        fit=Ridge(alpha=4.,fit_intercept=False).fit(X,y-avg,sample_weight=weight/weight.mean())
        result[f"adj_{comp}_off"]=avg+fit.coef_[:n]
        result[f"adj_{comp}_def"]=avg+fit.coef_[n:]
    return result

def add_adjusted_features(hist,live,pbp):
    teams=sorted(set(pbp.team)|set(pbp.opponent_team))
    all_rows=pd.concat([hist[["season","week"]],live[["season","week"]]]).drop_duplicates()
    snapshots=[]
    for season,week in all_rows.itertuples(index=False,name=None):
        x=adjusted_snapshot(pbp,teams,season,week)
        x["season"]=season;x["week"]=week
        snapshots.append(x)
    if not snapshots:
        return hist,live,[]
    snapshots=pd.concat(snapshots,ignore_index=True)
    cols=[c for c in snapshots if c.startswith("adj_")]
    def attach(frame):
        for side in ("home","away"):
            other=snapshots.rename(columns={"team":f"{side}_team",**{c:f"{side}_{c}" for c in cols}})
            frame=frame.merge(other,on=["season","week",f"{side}_team"],how="left",validate="many_to_one")
        return frame
    return attach(hist),attach(live),[f"{side}_{c}" for side in ("home","away") for c in cols]
