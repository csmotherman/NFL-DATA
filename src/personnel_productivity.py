"""Team productivity conditional on pregame personnel signals.

Separate source eras: timestamped injury reports and timestamped depth charts.
Compare matched annual holdouts against identical team/opponent baseline.
No actual game participants or volume are used as predictors.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from personnel_redistribution import prepare_chart,chart_at,prior
from qb_availability_research import prepare_injuries
from injury_workload_research import known_out
from data_contract import kickoff_utc,normalize_teams
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from football_drive_audit import COLS,scoring_ledger
from data_join_audit import play_masks
from matchup_needle_research import fit_predict

KEY=["game_id","team"]
POPS=("dropbacks","identified_targets","designed_rushes")
POS=("QB","RB","WR","TE")
RATES=("epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","sack_rate","snaps","drives","clock","neutral_clock")
BASE=["home"]+[prefix+k+"_"+str(w) for prefix in ("","opp_def_","opp_off_") for k in RATES for w in (3,8)]
TARGETS=["off_core_points","reg_points","regulation_snaps","scrimmage_drives","reg_dropbacks","reg_designed_runs","reg_targets","reg_dropback_rate","reg_epa","reg_db_epa","reg_run_epa"]

def regulation(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    p=scoring_ledger(p)
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate plays")
    m=play_masks(p);p["scrim"]=m["scrimmage"].fillna(False)
    p["db"]=m["dropback"].fillna(False);p["run"]=m["designed_rush"].fillna(False);p["target"]=m["target"].fillna(False)
    off_delta=p.posteam_score_post-p.posteam_score
    p["off_core_points"]=6*(p.scrim&off_delta.eq(6)&p.touchdown.eq(1)&p.td_team.eq(p.posteam)).fillna(False).astype(int)+3*(p.field_goal_attempt.eq(1)&p.field_goal_result.eq("made")&off_delta.eq(3)).fillna(False).astype(int)
    p["scrim_epa"]=pd.to_numeric(p.epa,errors="coerce").where(p.scrim)
    p["db_epa"]=p.scrim_epa.where(p.db);p["run_epa"]=p.scrim_epa.where(p.run)
    a=p.loc[p.posteam.notna()].groupby(["game_id","posteam"]).agg(off_core_points=("off_core_points","sum"),reg_dropbacks=("db","sum"),reg_designed_runs=("run","sum"),reg_targets=("target","sum"),reg_epa=("scrim_epa","mean"),reg_db_epa=("db_epa","mean"),reg_run_epa=("run_epa","mean")).reset_index().rename(columns={"posteam":"team"})
    a=normalize_teams(a)
    a["reg_dropback_rate"]=a.reg_dropbacks/(a.reg_dropbacks+a.reg_designed_runs).replace(0,np.nan)
    pts=p.groupby("game_id")[["home_delta","away_delta"]].sum().reset_index().merge(s[["game_id","home_team","away_team"]],on="game_id",validate="one_to_one")
    b=pd.concat([pts[["game_id",side+"_team",side+"_delta"]].rename(columns={side+"_team":"team",side+"_delta":"reg_points"}) for side in ("home","away")],ignore_index=True)
    a=a.merge(b,on=KEY,validate="one_to_one")
    if (a.off_core_points>a.reg_points).any():raise ValueError("Offensive score exceeds total")
    return a

def workload_features(history,chart,out,posmap):
    features={}
    for pop in POPS:
        h=history.get(pop,pd.DataFrame(columns=["actor_id","opportunities","game_id"]))
        counts=h.groupby("actor_id").opportunities.sum()
        n=float(counts.sum());prefix=pop+"_"
        if n<=0:
            for k in ("out_share","chart_unlisted_share","chart_top_share","chart_new_count","chart_return_count",*["out_"+p for p in POS]):features[prefix+k]=np.nan
            continue
        share=counts/n
        features[prefix+"out_share"]=float(share.loc[share.index.isin(out)].sum())
        for pos in POS:
            features[prefix+"out_"+pos]=float(sum(v for pid,v in share.items() if pid in out and posmap.get(pid)==pos))
        eligible={pid for pid,(pos,rank) in chart.items() if pos in (("QB",) if pop=="dropbacks" else ("RB","WR","TE") if pop=="identified_targets" else POS)}
        top={pid for pid in eligible if chart[pid][1]==1}
        features[prefix+"chart_unlisted_share"]=float(share.loc[~share.index.isin(eligible)].sum()) if chart else np.nan
        features[prefix+"chart_top_share"]=float(share.loc[share.index.isin(top)].sum()) if chart else np.nan
        features[prefix+"chart_new_count"]=float(len(eligible-set(counts.index))) if chart else np.nan
        features[prefix+"chart_return_count"]=float(len(top-set(counts.index))) if chart else np.nan
    return features

def build(ctx,ledger,stats,schedule,inj,charts):
    s=schedule.copy();s["kickoff"]=kickoff_utc(s);s["gameday"]=pd.to_datetime(s.gameday)
    x=ctx.merge(s[["game_id","home_team","kickoff"]],on="game_id",validate="many_to_one")
    x["gameday"]=pd.to_datetime(x.gameday);x["home"]=x.team.eq(x.home_team).astype(int)
    cols=[k for k in BASE if k.startswith("opp_off_")]
    opp=[k.removeprefix("opp_off_") for k in cols]
    x=x.merge(x[KEY+opp].rename(columns={"team":"opponent_team",**dict(zip(opp,cols))}),on=["game_id","opponent_team"],validate="one_to_one")
    st=stats.merge(s[["game_id","season","week","gameday"]],on="game_id",validate="many_to_one")
    lookup={(gid,team,pop):v for (gid,team,pop),v in ledger.groupby(["game_id","team","population"],sort=False)}
    rows=[]
    for (year,week),g in x.groupby(["season","week"]):
        cut=g.gameday.min();h=prior(x,year,week,cut)
        ph=prior(st,year,week,cut).sort_values(["gameday","game_id"])
        posmap=ph.loc[ph.position.isin(POS)].drop_duplicates("player_id",keep="last").set_index("player_id").position.to_dict()
        for r in g.itertuples(index=False):
            prev=h.loc[h.team.eq(r.team)].sort_values(["gameday","game_id"]).tail(3)
            if len(prev)<3 or pd.isna(r.kickoff):continue
            cutoff=r.kickoff-pd.Timedelta(hours=1)
            out=known_out(inj[year],r.team,week,cutoff) if year in inj else set()
            chart,status=chart_at(charts[year],r.team,cutoff) if year in charts else ({},"missing")
            history={}
            for pop in POPS:
                v=[lookup.get((gid,r.team,pop)) for gid in prev.game_id]
                v=[a for a in v if a is not None]
                if v:history[pop]=pd.concat(v,ignore_index=True)
            f=workload_features(history,chart,out,posmap)
            rows.append(dict(game_id=r.game_id,team=r.team,injury_source=year in inj,chart_covered=bool(chart),**f))
        print("PRODUCTIVITY_WEEK",int(year),int(week),len(g),flush=True)
    return x.merge(pd.DataFrame(rows),on=KEY,validate="one_to_one")

def evaluate(x):
    rows=[]
    injury=[p+"_"+k for p in POPS for k in ("out_share",*["out_"+v for v in POS])]
    chart=[p+"_"+k for p in POPS for k in ("chart_unlisted_share","chart_top_share","chart_new_count","chart_return_count")]
    for era,flag,features in (("injury","injury_source",injury),("chart","chart_covered",chart)):
        g=x.loc[x[flag]].copy()
        if g.empty:continue
        for year in sorted(g.season.unique()):
            tr=g.loc[g.season.lt(year)];te=g.loc[g.season.eq(year)]
            if len(tr)<300 or len(te)<100:continue
            for target in TARGETS:
                a=tr.loc[tr[target].notna()];b=te.loc[te[target].notna()]
                if len(a)<200 or len(b)<100:continue
                for name,cols in (("baseline",BASE),("personnel",BASE+features)):
                    pred,_,_=fit_predict(a,b,target,cols)
                    z=b[KEY+["season","week"]].copy();z["era"]=era;z["target"]=target;z["variant"]=name;z["actual"]=b[target].to_numpy();z["pred"]=pred
                    z["major_change"]=b[[p+"_out_share" for p in POPS]].max(axis=1).ge(.10).to_numpy() if era=="injury" else b.dropbacks_chart_top_share.lt(.50).to_numpy()
                    rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);out=[]
    for (era,year,target),g in x.groupby(["era","season","target"]):
        for group,h in (("all",g),("major_change",g.loc[g.major_change])):
            if h.empty:continue
            p=h.pivot(index=KEY,columns="variant",values="pred")
            y=h.loc[h.variant.eq("baseline")].set_index(KEY).actual.reindex(p.index)
            if p.isna().any().any():raise ValueError("Unmatched forecasts")
            b=abs(p.baseline-y);v=abs(p.personnel-y)
            d=(v-b).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)));boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            out.append(dict(era=era,season=int(year),target=target,group=group,n=len(p),baseline=float(b.mean()),personnel=float(v.mean()),delta_95=np.quantile(boot,[.025,.975]).tolist(),mean_adjustment=float(abs(p.personnel-p.baseline).mean())))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/personnel_productivity");out.mkdir(parents=True,exist_ok=True)
    ss=[];ls=[];st=[];rs=[];inj={};charts={};coverage=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        ss.append(s);ls.append(pd.read_parquet(f"reports/player_opportunities/opportunities_{year}.parquet"))
        raw=nfl.load_pbp([year]).select(COLS).to_pandas()
        rs.append(regulation(raw,s))
        p=nfl.load_player_stats([year],summary_level="week").to_pandas()
        st.append(p.loc[p.game_id.isin(s.game_id)&p.player_id.notna(),["game_id","player_id","position"]].drop_duplicates())
        info={"season":year}
        try:
            v=prepare_injuries(nfl.load_injuries([year]).to_pandas())
            if len(v):inj[year]=v
            info["injury_rows"]=len(v)
        except Exception as e:info["injury_error"]=str(e)[:200]
        try:
            v=prepare_chart(nfl.load_depth_charts([year]).to_pandas())
            if len(v):charts[year]=v
            info["chart_rows"]=len(v)
        except Exception as e:info["chart_error"]=str(e)[:200]
        coverage.append(info);print("PRODUCTIVITY_SOURCE",json.dumps(info),flush=True)
    ctx=pd.read_parquet("reports/football_context/context_panel.parquet");ctx=ctx.loc[ctx.season.between(2020,a.end)]
    r=pd.concat(rs,ignore_index=True)
    x=build(ctx.merge(r,on=KEY,validate="one_to_one"),pd.concat(ls,ignore_index=True),pd.concat(st,ignore_index=True),pd.concat(ss,ignore_index=True),inj,charts)
    if not (x.reg_dropbacks+x.reg_designed_runs).eq(x.regulation_snaps).all():raise ValueError("Regulation play family mass mismatch")
    p=evaluate(x);r=summarize(p)
    x.to_parquet(out/"panel.parquet",index=False);p.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"coverage":coverage,"results":r,"limitations":["Separate era-specific fits; no injury imputation into chart era. Chart membership is not verified active status. Retained historical revisions may be incomplete.","Three-game analytical workload features include overtime; targets are regulation only. Offensive core points count scrimmage TDs and made FGs, excluding conversions and other scores. No causal interpretation.","Chart major-change subgroup is prior QB first-rank share below 50%, not confirmed starter change. Injuries subgroup prior known-out share >=10%. Fixed thresholds and ridge penalty exploratory; repeated historical folds not prospective validation.","Baseline uses identical prior offense/defense/opp offense rates, home and pace; no actual game state. Paired game bootstrap does not account for serial dependence or multiplicity. No production change."]},indent=2)+"\n")
    print("PRODUCTIVITY_RESULTS",json.dumps([q for q in r if q["season"] in (2023,2024,2026)]),flush=True)
if __name__=="__main__":main()
