"""Chronological descriptive research on the football facts, not a betting model.
Compare prior-three/eight-game team measures with the next game, including
stability and relationships to future score, margin, and play volume.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from nfl_edge import normalize_schedule,configure_cache
from schedule_loader import load_nflverse_schedules

def build_panel(facts,schedule):
    f=facts.loc[facts.role.eq("team")].copy()
    f["feature"]=f.metric+"__"+f.split
    keys=["game_id","season","week","team","opponent_team"]
    a=f.pivot(index=keys,columns="feature",values="numerator")
    b=f.pivot(index=keys,columns="feature",values="denominator")
    a=a.sort_index();b=b.reindex(a.index)
    fcols=list(a.columns)
    # One observation per team/game and only prior calendar weeks. Same-week
    # or future postponed games never enter the rolling observation.
    base=a.reset_index()[keys].copy()
    base["obs_id"]=np.arange(len(base))
    s=schedule.copy()
    s["kickoff_date"]=pd.to_datetime(s.gameday,errors="coerce")
    home=s[["game_id","home_team","home_score","away_score","kickoff_date"]].rename(columns={"home_team":"team","home_score":"points","away_score":"allowed"})
    away=s[["game_id","away_team","away_score","home_score","kickoff_date"]].rename(columns={"away_team":"team","away_score":"points","home_score":"allowed"})
    base=base.merge(pd.concat([home,away]),on=["game_id","team"],how="inner",validate="one_to_one")
    base=base.sort_values(["team","kickoff_date","season","week"])
    arr=a.to_numpy(dtype=float);den=b.to_numpy(dtype=float)
    histories=[]
    for team,g in base.groupby("team",sort=False):
        indices=g.obs_id.to_numpy()
        for i,(_,row) in enumerate(g.iterrows()):
            prior=g.iloc[:i]
            prior=prior.loc[(prior.kickoff_date.lt(row.kickoff_date))&((prior.season<row.season)|((prior.season==row.season)&(prior.week<row.week)))]
            # Avoid stale multi-year profiles when a data source is absent.
            prior=prior.loc[prior.season.ge(row.season-1)]
            idx=prior.obs_id.to_numpy()
            for w in (3,8):
                use=idx[-w:]
                n=np.nansum(arr[use],axis=0);d=np.nansum(den[use],axis=0)
                v=np.divide(n,d,out=np.full(len(fcols),np.nan),where=d>=10)
                histories.append(pd.DataFrame({"game_id":row.game_id,"team":team,"season":row.season,"week":row.week,
                    "window":w,"feature":fcols,"past_value":v,"past_denominator":d,
                    "next_value":np.divide(arr[row.obs_id],den[row.obs_id],out=np.full(len(fcols),np.nan),where=den[row.obs_id]>0),
                    "next_denominator":den[row.obs_id],"points":row.points,"allowed":row.allowed,
                    "margin":row.points-row.allowed,"next_scrimmage_plays":den[row.obs_id,fcols.index("dropback_rate__all")] if "dropback_rate__all" in fcols else np.nan}))
    return pd.concat(histories,ignore_index=True)

def summarize(panel):
    rows=[]
    for (feature,window),g in panel.groupby(["feature","window"]):
        for target in ("next_value","points","allowed","margin","next_scrimmage_plays"):
            z=g[["past_value",target]].replace([np.inf,-np.inf],np.nan).dropna()
            if target=="next_value":
                z=z.loc[g.loc[z.index,"next_denominator"].ge(5)]
            if len(z)<100 or z.past_value.nunique()<3 or z[target].nunique()<3:continue
            r=spearmanr(z.past_value,z[target]).statistic
            if not np.isfinite(r):continue
            rows.append({"feature":feature,"window":int(window),"target":target,"paired_team_games":len(z),
                         "spearman":round(float(r),4)})
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=int,default=2014);p.add_argument("--end",type=int,required=True)
    p.add_argument("--facts-dir",default="reports/football_facts");p.add_argument("--output-dir",default="reports/football_research")
    a=p.parse_args();configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(a.start,a.end+1))
    facts=pd.concat([pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet") for y in years],ignore_index=True)
    schedule=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    schedule=schedule.loc[schedule.game_type.eq("REG")&schedule.home_score.notna()&schedule.away_score.notna()]
    panel=build_panel(facts,schedule)
    panel[["game_id","team","window","feature","past_value","past_denominator"]].to_parquet(out/"pregame_feature_panel.parquet",index=False)
    summary=summarize(panel);summary.to_csv(out/"stability_and_associations.csv",index=False)
    # Report latest full holdout season separately; do not use future-season
    # measurements to select a model or infer significance from correlated rows.
    holdout=summarize(panel.loc[panel.season.eq(a.end-1)])
    holdout.to_csv(out/"last_full_season_associations.csv",index=False)
    for target in ("next_value","points","margin","next_scrimmage_plays"):
        z=summary.loc[summary.target.eq(target)].copy()
        z=z.loc[z.paired_team_games.ge(500)].assign(abs_r=lambda x:x.spearman.abs()).sort_values("abs_r",ascending=False).head(10)
        print("ASSOCIATION",target,z.to_json(orient="records"),flush=True)
    print("PANEL_ROWS",len(panel),"FEATURES",panel.feature.nunique(),flush=True)
    (out/"research_report.json").write_text(json.dumps({"panel_rows":len(panel),"features":int(panel.feature.nunique()),
        "method":"Prior 3/8 games, denominator-weighted; Spearman descriptive associations, min 10 past observations, min 5 next observations for stability. No causal or predictive superiority claim.",
        "limitations":["Correlated team-game observations; no p-values or significance claims.","Team-offense features only in this initial analysis; opponent and personnel adjustment next.","Historical seasons use latest corrected source data, not archived publication timestamps.","Sparse splits and missing charting require separate assessment."]},indent=2)+"\n")
if __name__=="__main__":main()
