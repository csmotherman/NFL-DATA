"""Measure incremental quarterback information and market benchmark.
All QB efficiencies calculated from prior games only; actual current-game QB
used solely for explicitly labeled oracle diagnostic and evaluation labels.
Final-game scores (including OT) are modeled separately from regulation.
Historical schedule lines lack independently archived quote times; diagnostic.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from data_contract import normalize_teams
from long_game_benchmark import KEY,Y,scores
from advanced_game_tournament import kalman_features,matched_summary

def qb_rows(raw,s):
    a=normalize_teams(raw.copy())
    required=["game_id","team","player_id","position","attempts","sacks_suffered","passing_epa"]
    if "sacks_suffered" not in a and "sacks" in a:a["sacks_suffered"]=a.sacks
    if set(required)-set(a):raise ValueError("Missing QB columns "+str(set(required)-set(a)))
    a=a.loc[a.game_id.isin(s.game_id)&a.position.eq("QB")&a.player_id.notna(),required].copy()
    if a.duplicated(["game_id","team","player_id"]).any():raise ValueError("Duplicate QB games")
    a["db"]=pd.to_numeric(a.attempts,errors="coerce")+pd.to_numeric(a.sacks_suffered,errors="coerce")
    a["epa"]=pd.to_numeric(a.passing_epa,errors="coerce")
    a=a.loc[a.db.gt(0)].copy()
    a["epa_n"]=a.db.where(a.epa.notna(),0.)
    a["epa"]=a.epa.fillna(0.)
    return a.merge(s[["game_id","season","week","gameday"]],on="game_id",validate="many_to_one")

def profile(h,pid,league):
    if pd.isna(pid):return (league,0.)
    g=h.loc[h.player_id.eq(pid)].sort_values(["gameday","game_id"]).tail(16)
    # Strong shrinkage toward historical league average; weight 16 game history.
    n=float(g.epa_n.sum());return ((float(g.epa.sum())+150*league)/(n+150),n)

def qb_panel(d,q,charts):
    ts={k:g for k,g in q.groupby("team")};ps={k:g for k,g in q.groupby("player_id")}
    empty=q.iloc[:0];chart=charts.set_index(["game_id","team"]) if len(charts) else pd.DataFrame()
    if len(chart) and chart.index.duplicated().any():raise ValueError("Duplicate timestamp-qualified chart")
    rows=[]
    for (year,week),g in d.groupby(["season","week"]):
        cut=g.gameday.min()
        earlier=q.loc[q.gameday.lt(cut)&q.season.ge(year-1)&((q.season.lt(year))|(q.season.eq(year)&q.week.lt(week)))]
        league=float(earlier.epa.sum()/earlier.epa_n.sum()) if earlier.epa_n.sum()>0 else 0.
        def past(x):return x.loc[x.gameday.lt(cut)&x.season.ge(year-2)&((x.season.lt(year))|(x.season.eq(year)&x.week.lt(week)))]
        def rating(pid):
            return profile(past(ps.get(pid,empty)),pid,league)
        for r in g.itertuples(index=False):
            z=dict(game_id=r.game_id)
            for side in ("home","away"):
                t=getattr(r,side+"_team");h=past(ts.get(t,empty))
                ids=h[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"])
                recent=h.loc[h.game_id.isin(ids.tail(3).game_id)]
                last=h.loc[h.game_id.isin(ids.tail(1).game_id)].sort_values(["db","player_id"],ascending=[False,True])
                prev=last.player_id.iloc[0] if len(last) else None
                a=h.loc[h.game_id.eq(r.game_id)] # strictly empty by construction
                if len(a):raise ValueError("Current game leakage")
                actual=ts.get(t,empty);actual=actual.loc[actual.game_id.eq(r.game_id)].sort_values(["db","player_id"],ascending=[False,True])
                actual_id=actual.player_id.iloc[0] if len(actual) else None
                a=recent.groupby("player_id").db.sum().sort_values(ascending=False)
                previous,n=rating(prev)
                mixture=float(sum(v*rating(k)[0] for k,v in a.items())/a.sum()) if a.sum()>0 else league
                share=float(a.max()/a.sum()) if a.sum()>0 else 0.
                chart_id=None
                if len(chart) and (r.game_id,t) in chart.index:
                    c=chart.loc[(r.game_id,t)]
                    if c.status=="ok" and pd.notna(c.top_qb):chart_id=c.top_qb
                scenario=chart_id if chart_id is not None else prev
                selected,sn=rating(scenario)
                oracle,on=rating(actual_id)
                z.update({side+"_qb_previous":previous,side+"_qb_previous_n":np.log1p(n),
                    side+"_qb_mix":mixture,side+"_qb_share":share,side+"_qb_chart":selected,
                    side+"_qb_chart_n":np.log1p(sn),side+"_qb_chart_present":int(chart_id is not None),
                    side+"_qb_chart_delta":selected-mixture,side+"_qb_oracle":oracle,
                    side+"_qb_oracle_n":np.log1p(on),side+"_qb_changed":int(pd.notna(prev) and pd.notna(actual_id) and prev!=actual_id),
                    side+"_qb_previous_correct":int(pd.notna(prev) and prev==actual_id),
                    side+"_qb_chart_correct":int(chart_id is not None and chart_id==actual_id),
                    side+"_qb_actual_known":int(pd.notna(actual_id))})
            rows.append(z)
    return pd.DataFrame(rows)

def final_scores(d,point,target):
    out=[]
    for name,g in point.groupby("model"):
        for year,te in g.groupby("season"):
            h=g.loc[g.season.between(year-3,year-1)]
            if len(h)<250:continue
            e=h[["yh","ya"]].to_numpy(float)-h[["ph","pa"]].to_numpy(float)
            for r in te.itertuples(index=False):
                a=np.maximum(0,np.rint(np.array([r.ph,r.pa])+e));w=np.full(len(a),1/len(a))
                z=scores(a,w,r.yh,r.ya)
                out.append(dict(game_id=r.game_id,season=int(year),week=int(r.week),model=name,**z))
    return pd.DataFrame(out)

def evaluate(d):
    core=[c for c in d if c.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]+["neutral","rest_diff","elo_diff"]
    dynamic=[c for c in d if c.startswith("kal_")]
    eff=[c for c in d if c.startswith(("home_pre_","away_pre_")) and c not in ("home_pre_games","away_pre_games")]
    prev=[side+"_qb_"+k for side in ("home","away") for k in ("previous","previous_n","mix","share")]
    chart=[side+"_qb_"+k for side in ("home","away") for k in ("chart","chart_n","chart_delta")]
    oracle=[side+"_qb_"+k for side in ("home","away") for k in ("oracle","oracle_n")]
    configs={"team_elo":core,"team_dynamic":core+dynamic+eff,"previous_qb":core+dynamic+eff+prev,
             "chart_qb":core+dynamic+eff+prev+chart,"oracle_diagnostic":core+dynamic+eff+prev+oracle}
    out=[]
    for target,labels in (("regulation",Y),("final",["home_score","away_score"])):
        rows=[]
        for year in range(2013,2027):
            tr=d.loc[d.season.lt(year)];te=d.loc[d.season.eq(year)]
            if te.empty or len(tr)<500:continue
            for name,cols in configs.items():
                cols=list(dict.fromkeys(c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1))
                m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=150.)).fit(tr[cols],tr[labels])
                p=np.maximum(0,m.predict(te[cols]))
                z=te[KEY+labels].rename(columns={labels[0]:"yh",labels[1]:"ya"}).copy()
                z["ph"]=p[:,0];z["pa"]=p[:,1];z["model"]=name;rows.append(z)
            if target=="final":
                # Recorded schedule line, not an input to independent models.
                q=te.loc[te.spread_line.notna()&te.total_line.notna(),KEY+labels+["spread_line","total_line"]].copy()
                q=q.rename(columns={labels[0]:"yh",labels[1]:"ya"})
                q["ph"]=(q.total_line+q.spread_line)/2;q["pa"]=(q.total_line-q.spread_line)/2;q["model"]="market_reference"
                rows.append(q[KEY+["yh","ya","ph","pa","model"]])
        p=pd.concat(rows,ignore_index=True);x=final_scores(d,p,target);x["target"]=target;out.append(x)
    return pd.concat(out,ignore_index=True)

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/qb_game_increment");out.mkdir(parents=True,exist_ok=True)
    d=pd.read_parquet("reports/long_game_benchmark/panel.parquet")
    d["gameday"]=pd.to_datetime(d.gameday)
    ss=[];rows=[];coverage=[]
    for year in range(2010,2027):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        if year==2026:s=s.loc[s.week.lt(15)]
        q=qb_rows(nfl.load_player_stats([year],summary_level="week").to_pandas(),s)
        rows.append(q);coverage.append(dict(season=year,qb_rows=len(q),games=q.game_id.nunique(),epa_coverage=float(q.epa_n.sum()/q.db.sum())))
        print("QB_GAME_SOURCE",json.dumps(coverage[-1]),flush=True)
    chart=pd.read_parquet("reports/qb_availability/asof_candidates.parquet")
    chart=chart.loc[chart.hours_before_kickoff.eq(1)]
    f=qb_panel(d,pd.concat(rows,ignore_index=True),chart);d=d.merge(f,on="game_id",validate="one_to_one")
    d=d.merge(kalman_features(d),on="game_id",validate="one_to_one")
    x=evaluate(d)
    x=x.merge(f[["game_id","home_qb_changed","away_qb_changed","home_qb_chart_present","away_qb_chart_present"]],on="game_id",validate="many_to_one")
    result=[]
    for target,g in x.groupby("target"):
        for cohort,h in (("all",g),("qb_change",g.loc[g.home_qb_changed.eq(1)|g.away_qb_changed.eq(1)]),("chart_present",g.loc[g.home_qb_chart_present.eq(1)&g.away_qb_chart_present.eq(1)])):
            if h.empty:continue
            # Restrict the market comparison to exactly the same available games.
            if target=="final":
                ids=h.loc[h.model.eq("market_reference"),"game_id"]
                h=h.loc[h.game_id.isin(ids)]
            for r in matched_summary(h,baseline="team_dynamic"):
                result.append(dict(target=target,cohort=cohort,**r))
    availability=[]
    for year,g in d.groupby("season"):
        for side in ("home","away"):
            n=g[side+"_qb_actual_known"].sum();c=g[side+"_qb_chart_present"].sum()
            availability.append(dict(season=int(year),side=side,actual_known=int(n),previous_correct=int(g[side+"_qb_previous_correct"].sum()),chart_present=int(c),chart_correct=int(g[side+"_qb_chart_correct"].sum())))
    x.to_parquet(out/"scores.parquet",index=False);f.to_parquet(out/"qb_features.parquet",index=False);pd.DataFrame(result).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":result,"coverage":coverage,"availability":availability,"limitations":["Prior boxscore QB attempts plus sacks, not scramble-complete dropbacks. Ratings shrink prior 16 games toward contemporaneous league mean. No current-game player outcomes in deployable inputs. Actual-dominant-QB oracle is deliberately retrospective and never eligible for deployment. Chart available principally 2025–26, 1h before kickoff; archival revision history incomplete. Chart falls back to previous QB when missing; early-season training may lack chart switches.","Final-game model fitted directly to actual scoreboard totals including OT; empirical residual distribution does not model OT explicitly or preserve key score frequencies. Schedule lines are an untimestamped historical market reference, not necessarily confirmed closing quotes. Final comparison on market-available common games only; no market features in independent forecasts.","Fixed ridge, prior-year training and three years of earlier OOS paired residuals. QB-change cohort defined retrospectively, diagnostic only. Model selection remains exploratory; fresh future evaluation required."]},indent=2,allow_nan=False)+"\n")
    print("QB_GAME_RESULTS",json.dumps([r for r in result if r["window"] in ("2025","2026")]),flush=True)
    print("QB_GAME_AVAILABILITY",json.dumps([r for r in availability if r["season"]>=2025]),flush=True)
if __name__=="__main__":main()
