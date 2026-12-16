"""Matched-sample feature-family experiments, not production model training.
Fixed ridge penalty, chronological season folds, common observations, no market
inputs or feature selection on held-out results. Historical corrected data.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from football_research import build_panel
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def wide_history(panel,prefix):
    x=panel.loc[panel.window.eq(8),["game_id","team","feature","past_value"]].copy()
    wide=x.pivot(index=["game_id","team"],columns="feature",values="past_value")
    wide.columns=[prefix+c for c in wide.columns]
    return wide.reset_index()

def build_game_table(off,defense,context,schedule):
    keys=["game_id","team"]
    # Defensive history is production allowed by that team in its own prior games.
    all_features=off.merge(defense,on=keys,validate="one_to_one")
    wanted=[c for c in context if c.endswith("_8") and not c.endswith("_8_n")]
    actual=["regulation_snaps","scrimmage_drives","actual_clock","actual_neutral_clock","actual_dropback_rate"]
    c=context[keys+wanted+actual].copy()
    all_features=all_features.merge(c,on=keys,validate="one_to_one")
    # Exactly one game row; no doubled pseudo-independent observations.
    g=schedule[["game_id","season","week","home_team","away_team","home_score","away_score","spread_line","total_line"]].copy()
    for side in ("home","away"):
        z=all_features.rename(columns={"team":side+"_team",**{k:side+"_"+k for k in all_features if k not in keys}})
        g=g.merge(z,on=["game_id",side+"_team"],validate="one_to_one")
    g["margin"]=g.home_score-g.away_score;g["total"]=g.home_score+g.away_score
    g["home_win"]=(g.margin>0).astype(float).where(g.margin.ne(0))
    g["total_snaps"]=g.home_regulation_snaps+g.away_regulation_snaps
    g["total_scrimmage_drives"]=g.home_scrimmage_drives+g.away_scrimmage_drives
    return g

def groups(columns):
    # Prespecified metric families. Rates are descriptive, not assumed causal.
    basic=[];situational=[];tactical=[];pace=[]
    basic_names={"epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","sack_rate","success_rate","qb_epa"}
    situation_names={"target_share","target_epa","rush_direction_share","cpoe_pp","completion_rate","air_yards",
                     "yac","yac_over_expected","explosive_dropback","explosive_rush","third_down_conversion","fourth_down_conversion","proe_pp","qb_hit_rate"}
    for c in columns:
        if c.startswith(("home_off_","away_off_","home_def_","away_def_")):
            name,sep,split=c.split("_",2)[2].partition("__")
            if not sep:continue
            if name in basic_names and split=="all":basic.append(c)
            elif name.startswith(("is_","n_")) or name=="blitz_rate" or split.startswith("is_") or split in ("blitz","no_blitz"):tactical.append(c)
            elif name in situation_names or (name in basic_names and split!="all") or name in ("shotgun_rate","no_huddle_rate"):
                situational.append(c)
        elif c.startswith(("home_","away_")) and c.endswith("_8") and any(c.endswith("_"+n+"_8") for n in ("snaps","drives","clock","neutral_clock")):pace.append(c)
    return {"basic":sorted(basic),"situational":sorted(situational),"tactical":sorted(tactical),"pace":sorted(pace)}

def compare(g,group):
    results=[]
    # FTN comparisons restricted to charting era on all alternatives.
    # All variants use identical test rows and target, with training-only
    # imputation. No filtering by the target or the best performing variant.
    variants={"basic":group["basic"],"basic_plus_situational":group["basic"]+group["situational"],
              "basic_plus_tactical":group["basic"]+group["tactical"],
              "basic_plus_pace":group["basic"]+group["pace"],
              "all_families":sum(group.values(),[])}
    targets=["margin","total","home_win","total_snaps","total_scrimmage_drives","home_actual_dropback_rate","away_actual_dropback_rate","home_actual_clock","away_actual_clock"]
    for year in (2023,2024,2025,2026):
        for target in targets:
            train=g.loc[g.season.between(2022,year-1)&g[target].notna()]
            test=g.loc[g.season.eq(year)&g[target].notna()]
            if len(train)<150 or len(test)<50:continue
            y=train[target].to_numpy();truth=test[target].to_numpy()
            for variant,cols in variants.items():
                use=[c for c in cols if train[c].notna().sum()>=30 and train[c].nunique()>1]
                if not use:continue
                estimator=LogisticRegression(C=.1,max_iter=1000) if target=="home_win" else Ridge(alpha=100.)
                model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),estimator).fit(train[use],y)
                pred=model.predict_proba(test[use])[:,1] if target=="home_win" else model.predict(test[use])
                score=float(np.mean((pred-truth)**2)) if target=="home_win" else float(np.mean(abs(pred-truth)))
                naive=np.mean(y)
                naive_score=float(np.mean((naive-truth)**2)) if target=="home_win" else float(np.mean(abs(naive-truth)))
                results.append(dict(season=year,target=target,variant=variant,train_games=len(train),test_games=len(test),features=len(use),
                                    metric="brier" if target=="home_win" else "mae",error=round(score,5),league_mean_error=round(naive_score,5)))
            if target in ("margin","total"):
                col="spread_line" if target=="margin" else "total_line"
                valid=test[col].notna()
                if valid.all():
                    results.append(dict(season=year,target=target,variant="market_reference",train_games=0,test_games=len(test),features=1,metric="mae",error=round(float((test[col]-test[target]).abs().mean()),5),league_mean_error=None))
    return pd.DataFrame(results)

def redundancy(g,group):
    rows=[]
    # Discovery years only; no 2025/26 outcome-driven feature selection.
    x=g.loc[g.season.between(2022,2024)]
    for family in ("situational","tactical"):
        for feature in group[family]:
            side=feature.split("_",2)[:2]
            candidate=[b for b in group["basic"] if b.split("_",2)[:2]==side]
            pairs=[]
            for b in candidate:
                z=x[[feature,b]].dropna()
                if len(z)<100 or z[feature].nunique()<3 or z[b].nunique()<3:continue
                r=z[feature].corr(z[b],method="spearman")
                if np.isfinite(r):pairs.append((abs(r),r,b,len(z)))
            if pairs:
                _,r,b,n=max(pairs)
                rows.append({"family":family,"feature":feature,"closest_basic_feature":b,"rho":round(float(r),4),"games":n})
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True)
    ap.add_argument("--facts-dir",default="reports/football_facts")
    ap.add_argument("--research-dir",default="reports/football_research")
    ap.add_argument("--context-dir",default="reports/football_context")
    ap.add_argument("--output-dir",default="reports/football_comparisons");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(2021,a.end+1))
    s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
    off=wide_history(pd.read_parquet(Path(a.research_dir)/"pregame_feature_panel.parquet"),"off_")
    f=pd.concat([pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet") for y in years],ignore_index=True)
    f=f.loc[f.role.eq("team")].copy()
    f[["team","opponent_team"]]=f[["opponent_team","team"]].to_numpy()
    de=wide_history(build_panel(f,s),"def_")
    context=pd.read_parquet(Path(a.context_dir)/"context_panel.parquet")
    g=build_game_table(off,de,context,s);group=groups(g.columns)
    r=compare(g,group);r.to_csv(out/"family_comparisons.csv",index=False)
    red=redundancy(g,group);red.to_csv(out/"redundancy.csv",index=False)
    print("FAMILY_COUNTS",json.dumps({k:len(v) for k,v in group.items()}),flush=True)
    for target in r.target.unique():
        z=r.loc[r.target.eq(target)&r.season.eq(2025)]
        print("FAMILY_2025",target,z[["variant","test_games","features","error"]].to_json(orient="records"),flush=True)
    if not red.empty:
        z=red.assign(abs_r=red.rho.abs()).nlargest(12,"abs_r")
        print("REDUNDANCY",z.to_json(orient="records"),flush=True)
    (out/"method.json").write_text(json.dumps({"families":group,"games":len(g),
        "method":"Fixed regularized models, same game rows per variant, sequential season holdouts (2023–2026), no odds as model inputs.",
        "limitations":["Retrospective exploratory folds, not fresh untouched confirmation.","No opponent-strength adjustment yet; defense features represent historical production allowed.","Imputation uses training medians; missing charting remains a source-coverage limitation.","No pregame personnel snapshots, no simulator, no wagering recommendations.","Clock and drive targets use research definitions, not official time of possession/all drives."]},indent=2)+"\n")
if __name__=="__main__":main()
