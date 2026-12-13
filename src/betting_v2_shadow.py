"""Shadow-only, point-in-time NFL market forecast and data audit.

Historical nflverse odds are closing prices; they are NOT verified Thursday
quotes. No wagering signals or production outputs are changed by this module.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CORE = ("attempts", "completions", "passing_yards", "passing_epa",
        "sacks_suffered", "carries", "rushing_yards", "rushing_epa",
        "passing_interceptions", "passing_first_downs", "rushing_first_downs",
        "rushing_fumbles_lost", "sack_fumbles_lost")
KEYS = ["game_id", "team"]
WEIGHTS = (0., .25, .5, .75, 1.)
MARKETS = {"spread": ("target_margin", "spread_line", "home_spread_odds", "away_spread_odds"),
           "total": ("target_total", "total_line", "over_odds", "under_odds")}

FRANCHISE_ALIASES = {"STL":"LA", "SD":"LAC", "OAK":"LV"}

def normalize_franchises(stats, schedule):
    """Use stable franchise keys without rewriting the source game IDs."""
    stats, schedule = stats.copy(), schedule.copy()
    for frame, fields in ((stats, ("team","opponent_team")),
                          (schedule, ("home_team","away_team"))):
        for field in fields:
            if field in frame:
                frame[field] = frame[field].replace(FRANCHISE_ALIASES)
    return stats, schedule

def audit(stats, schedule, today):
    """Fail closed rather than silently replacing unknown stats with zero."""
    required = {"game_id", "season", "week", "team", "opponent_team", *CORE}
    missing = sorted(required - set(stats.columns))
    if missing:
        raise ValueError(f"Missing required team-stat columns: {missing}")
    req = {"game_id", "season", "week", "gameday", "home_team", "away_team",
           "home_score", "away_score"}
    if req - set(schedule.columns):
        raise ValueError(f"Missing schedule fields: {sorted(req-set(schedule.columns))}")
    if schedule.game_id.isna().any() or schedule.game_id.duplicated().any():
        raise ValueError("Missing or duplicate schedule game ID")
    if schedule.gameday.isna().any() or schedule.home_team.isna().any() or schedule.away_team.isna().any():
        raise ValueError("Missing schedule date or team")
    if schedule.home_team.eq(schedule.away_team).any():
        raise ValueError("Self matchup")
    # Conservative cutoff: same-day games not used for training, even if scored.
    both = schedule.home_score.notna() & schedule.away_score.notna()
    prior = schedule.gameday.lt(pd.Timestamp(today))
    if ((schedule.home_score.notna() ^ schedule.away_score.notna()) & prior).any():
        raise ValueError("Partial historical score")
    if ((schedule.home_score.lt(0) | schedule.away_score.lt(0)) & both).any():
        raise ValueError("Negative score")
    final = schedule.loc[both & prior].copy()
    for column, expected in (("result", final.home_score-final.away_score),
                             ("total", final.home_score+final.away_score)):
        if column in final:
            known = final[column].notna()
            if not np.allclose(final.loc[known,column], expected[known]):
                raise ValueError(f"Schedule {column} disagrees with scores")
    # Verify schedule/team correspondence in both directions.
    expected = pd.concat([
        final[["game_id","season","week","home_team","away_team"]].rename(
            columns={"home_team":"team","away_team":"opponent_team"}),
        final[["game_id","season","week","away_team","home_team"]].rename(
            columns={"away_team":"team","home_team":"opponent_team"})], ignore_index=True)
    observed = stats.loc[stats.game_id.isin(final.game_id)].copy()
    if observed.duplicated(KEYS).any():
        raise ValueError("Duplicate final game/team statistics")
    check = expected.merge(observed[["game_id","team","season","week","opponent_team"]],
                           on=["game_id","team","season","week","opponent_team"],
                           how="outer", indicator=True)
    if not check["_merge"].eq("both").all():
        # Pair by game ID first, then inspect team IDs, seasons, weeks, opponents.
        bad = check.loc[check["_merge"].ne("both")]
        print("AUDIT mismatch counts by season and side:",
              bad.groupby(["season","_merge"],observed=True).size().to_dict(), flush=True)
        print("AUDIT mismatch sample:", bad.head(30).to_string(index=False), flush=True)
        print("AUDIT source team aliases:", sorted(observed.team.dropna().unique()), flush=True)
        print("AUDIT schedule team aliases:", sorted(expected.team.dropna().unique()), flush=True)
        for y in sorted(final.season.unique()):
            a = expected.loc[expected.season.eq(y)]
            b = observed.loc[observed.season.eq(y)]
            j = a.merge(b[["game_id","team","season","week","opponent_team"]],
                        on=["game_id","team"],how="outer",indicator=True,
                        suffixes=("_schedule","_stats"))
            matched = j["_merge"].eq("both")
            print("AUDIT season", y, "expected",len(a),"observed",len(b),
                  "key_match",int(matched.sum()),
                  "week_mismatch",int((matched & j.week_schedule.ne(j.week_stats)).sum()),
                  "opponent_mismatch",int((matched & j.opponent_team_schedule.ne(j.opponent_team_stats)).sum()),
                  "season_mismatch",int((matched & j.season_schedule.ne(j.season_stats)).sum()),flush=True)
        raise ValueError(f"Missing or mismatched team rows: {check['_merge'].value_counts().to_dict()}")
    for c in CORE:
        v = pd.to_numeric(observed[c], errors="coerce")
        if not np.isfinite(v).all():
            raise ValueError(f"Nonfinite required statistic: {c}")
        if c not in ("passing_yards","rushing_yards","passing_epa","rushing_epa") and (v<0).any():
            raise ValueError(f"Negative count: {c}")
    if observed.completions.gt(observed.attempts).any():
        raise ValueError("Completions exceed attempts")
    return observed, final, {"completed_games":len(final), "matched_team_rows":len(observed),
        "completed_games_per_season":final.groupby("season").size().to_dict(),
        "unscored_prior_games":int((prior & ~both).sum()),
        "excluded_same_day_or_future_scored_games":int((~prior & both).sum()),
        "odds_coverage":{c:int(final[c].notna().sum()) for c in
                         ("spread_line","total_line","home_spread_odds","away_spread_odds",
                          "over_odds","under_odds") if c in final}}

def feature_rows(team_games, schedule, raw_features, target_season, target_week, rate_weights=None):
    """Build week-frozen features; no games from the target week enter live features."""
    tg = team_games.sort_values(["team","season","week","gameday","game_id"]).copy()
    if tg.duplicated(["team","season","week"]).any():
        raise ValueError("Multiple team games in one season/week; review schedule")
    # Use all seasons for rolling continuity; separate short and long windows.
    from data_contract import rolling_weights, upcoming_games
    rate_weights = rate_weights or {}
    def weights(frame, col):
        if col in rate_weights:
            w = frame[rate_weights[col]]
        else:
            w = rolling_weights(col, frame)
        return w.where(frame[col].notna() & w.gt(0))
    states = []
    for window in (3, 8):
        for col in raw_features:
            name = f"w{window}_{col}"
            w = weights(tg,col)
            roll = lambda x: x.shift().rolling(window,min_periods=3).sum()
            tg[name] = (tg[col]*w).groupby(tg.team).transform(roll) / w.groupby(tg.team).transform(roll)
            states.append(name)
    tg["history_games"] = tg.groupby("team").cumcount()
    def attach(games, left, right):
        out = games.copy()
        for side, state in (("home",left),("away",right)):
            keys = ["game_id","team"] if "game_id" in state.columns else ["team"]
            cols = keys+states+["history_games"]
            state = state[cols].rename(columns={c:f"{side}_{c}" for c in cols if c!="game_id"})
            lk = ["game_id",f"{side}_team"] if "game_id" in state else [f"{side}_team"]
            out = out.merge(state,on=lk,how="left",validate="one_to_one" if len(lk)==2 else "many_to_one")
        out["rest_diff"] = out.home_rest-out.away_rest
        out["neutral"] = out.location.astype(str).str.lower().eq("neutral").astype(int)
        out["target_margin"] = out.home_score-out.away_score
        out["target_total"] = out.home_score+out.away_score
        return out
    hist = attach(schedule.loc[schedule.game_id.isin(tg.game_id)],tg,tg)
    hist = hist.loc[hist.home_history_games.ge(3)&hist.away_history_games.ge(3)].copy()
    before = tg.loc[(tg.season<target_season)|((tg.season==target_season)&(tg.week<target_week))]
    rows=[]
    for team,g in before.groupby("team"):
        r={"team":team,"history_games":len(g)}
        for w in (3,8):
            for c in raw_features:
                recent=g.tail(w)
                v=recent[c]
                ww=weights(recent,c)
                r[f"w{w}_{c}"]=(v*ww).sum()/ww.sum() if ww.count()>=3 else np.nan
        rows.append(r)
    state=pd.DataFrame(rows,columns=["team","history_games"]+states)
    candidates=schedule.loc[(schedule.season==target_season)&(schedule.week==target_week)
                             &schedule.home_score.isna()&schedule.away_score.isna()]
    # Historical synthetic tests without kickoff fields retain their explicit fixtures.
    if "gametime" in schedule:
        candidates=upcoming_games(candidates)
    live=attach(candidates,state,state)
    live=live.loc[live.home_history_games.ge(3)&live.away_history_games.ge(3)].copy()
    features=[f"{s}_{c}" for s in ("home","away") for c in states]+["week","rest_diff","neutral","spread_line","total_line"]
    return hist,live,features

def model():
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                         StandardScaler(), Ridge(alpha=100.))

def select_weight(prior):
    # Fixed small grid, selected using past out-of-fold rows only.
    if prior.empty:
        return 0.
    return min(WEIGHTS,key=lambda w: np.mean(np.abs(prior.actual-prior.line-w*prior.raw_residual)))

def probs(line, center, errors):
    """Empirical integer-score outcomes including pushes; past OOF errors only."""
    if len(errors)<200:
        return np.nan,np.nan,np.nan
    outcomes=np.rint(center+np.asarray(errors,dtype=float))
    return float(np.mean(outcomes>line)),float(np.mean(outcomes==line)),float(np.mean(outcomes<line))

def metrics(rows):
    if rows.empty:
        return {}
    actual=rows.actual.to_numpy()
    line=rows.line.to_numpy()
    pred=rows.prediction.to_numpy()
    p=rows.p_positive/(rows.p_positive+rows.p_negative)
    valid=p.notna() & rows.actual.ne(rows.line)
    market_p=rows.market_p
    compare=valid & market_p.notna()
    return {"games":len(rows),"market_mae":float(np.mean(abs(actual-line))),
            "challenger_mae":float(np.mean(abs(actual-pred))),
            "probability_games":int(compare.sum()),
            "challenger_brier":float(np.mean((p[compare]-(rows.actual[compare]>rows.line[compare]))**2)) if compare.any() else None,
            "market_no_vig_brier":float(np.mean((market_p[compare]-(rows.actual[compare]>rows.line[compare]))**2)) if compare.any() else None}

def implied(odds):
    odds=pd.to_numeric(odds,errors="coerce")
    return pd.Series(np.where(odds>=100,100/(100+odds),
                     np.where(odds<=-100,-odds/(100-odds),np.nan)),index=odds.index)

def run_market(hist,live,features,market,season):
    target,line,positive,negative=MARKETS[market]
    data=hist.loc[hist[target].notna()&hist[line].notna()].copy()
    folds=[]
    for year in sorted(data.season.unique()):
        train=data.loc[data.season<year]
        test=data.loc[data.season==year]
        if len(train)<500 or test.empty:
            continue
        prior=pd.concat(folds,ignore_index=True) if folds else pd.DataFrame()
        weight=select_weight(prior)
        fit=model().fit(train[features],train[target]-train[line])
        r=pd.DataFrame({"season":year,"game_id":test.game_id,"actual":test[target],
                        "line":test[line],"raw_residual":fit.predict(test[features])})
        r["prediction"]=r.line+weight*r.raw_residual
        r["weight"]=weight
        a,b=implied(test[positive]),implied(test[negative])
        r["market_p"]=a/(a+b)
        errors=(prior.actual-prior.prediction).to_numpy() if not prior.empty else []
        r[["p_positive","p_push","p_negative"]]=pd.DataFrame(
            [probs(l,c,errors) for l,c in zip(r.line,r.prediction)],index=r.index)
        folds.append(r)
    if not folds:
        raise ValueError("Insufficient historical data for walk-forward")
    oof=pd.concat(folds,ignore_index=True)
    # Live fitting never consumes target-week or later rows. Freeze model weight
    # using seasons before the live season, preserving current-season shadow.
    prior=oof.loc[oof.season<season]
    w=select_weight(prior)
    fit=model().fit(data[features],data[target]-data[line])
    out=live.loc[live[line].notna(),["game_id","season","week","gameday","home_team","away_team",line,positive,negative]].copy()
    X=live.loc[out.index,features]
    out["market"]=market
    out["line"]=out[line]
    out["prediction"]=out.line+w*fit.predict(X) if len(X) else pd.Series(dtype=float)
    err=(prior.actual-prior.prediction).to_numpy()
    out[["p_positive","p_push","p_negative"]]=pd.DataFrame(
        [probs(l,c,err) for l,c in zip(out.line,out.prediction)],index=out.index,
        columns=["p_positive","p_push","p_negative"])
    out["status"]="RESEARCH_ONLY_UNVERIFIED_QUOTE_TIME"
    report={"live_weight":w,"by_season":{int(y):metrics(g) for y,g in oof.groupby("season")},
            "holdout_2025":metrics(oof.loc[oof.season==2025]),
            "current_season_shadow":metrics(oof.loc[oof.season==season]),
            "production_enabled":False}
    return oof,out,report

def main():
    from nfl_edge import (load_data,normalize_schedule,build_team_game_stats,
                          configure_cache,RAW_FEATURES)
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True)
    p.add_argument("--week",type=int,required=True)
    p.add_argument("--start-season",type=int,default=2014)
    p.add_argument("--output-dir",default="outputs/shadow_v2")
    p.add_argument("--pbp-dir",type=Path,default=None,help="Validated team-game Parquet partitions; optional for baseline comparison")
    args=p.parse_args()
    configure_cache(Path(".nfl_cache"))
    stats,schedule=load_data(list(range(args.start_season,args.season+1)))
    schedule=normalize_schedule(schedule)
    stats,schedule=normalize_franchises(stats,schedule)
    today=datetime.now(ZoneInfo("America/Detroit")).date()
    checked,final,audit_report=audit(stats,schedule,today)
    tg=build_team_game_stats(checked,final)
    raw_features=list(RAW_FEATURES)
    rate_weights={}
    pbp=None
    if args.pbp_dir is not None:
        from pregame_pbp import join_play_features, rate_specs, add_adjusted_features
        partitions=[args.pbp_dir/f"team_game_{year}.parquet" for year in range(args.start_season,args.season+1)]
        pbp=pd.concat([pd.read_parquet(path) for path in partitions],ignore_index=True)
        tg=join_play_features(tg,pbp)
        rate_weights=rate_specs()
        raw_features+=list(rate_weights)
    hist,live,features=feature_rows(tg,schedule,raw_features,args.season,args.week,rate_weights)
    if pbp is not None:
        hist,live,adjusted=add_adjusted_features(hist,live,pbp)
        features+=adjusted
    # Historical reruns cannot train on or evaluate games beyond the requested week.
    hist=hist.loc[(hist.season<args.season)|((hist.season==args.season)&(hist.week<args.week))]
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    report={"audit":audit_report,"as_of":str(today),"season":args.season,"week":args.week,
            "historical_games":len(hist),"upcoming_games":len(live),
            "feature_count":len(features),"pbp_features_enabled":pbp is not None,
            "limitations":["Historical closing lines are not timestamp-matched to live quotes.",
                           "No point-in-time injury, weather, QB availability or prop odds archive.",
                           "Source reconciliation is internal to nflverse; not independent box-score verification.",
                           "No real-money recommendations; model is a shadow challenger."]}
    for m in MARKETS:
        oof,pred,summary=run_market(hist,live,features,m,args.season)
        oof.to_csv(output/f"{m}_oof.csv",index=False)
        pred.to_csv(output/f"{m}_predictions.csv",index=False)
        report[m]=summary
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=int)+"\n")

if __name__=="__main__":
    main()
