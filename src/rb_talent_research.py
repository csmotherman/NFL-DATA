"""PRIME RB talent research v1: descriptive, not causal OL isolation.

Audit 2018–26 PBP, weekly NGS and PFR. Estimate jointly regularized
runner, team-season and opposing-defense-season effects. Validate stability
and portability using independent chronological slices, including movers.
Do not treat observed run direction/box as known pregame predictors.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr
from scipy import sparse
from data_contract import normalize_teams
from data_join_audit import play_masks
from football_facts import CORE
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["season","week","team","player_id"]
METRICS=("yards","epa","success","explosive","stuff_avoided")
CONTEXT=["down_bin","distance_bin","field_bin","lead_bin","clock_bin","direction","gap","shotgun_bin","home_bin","down_distance"]
ALIASES={"LAR":"LA","OAK":"LV","SD":"LAC","STL":"LA","JAC":"JAX","WSH":"WAS"}

def clean_team(x):
    return x.replace(ALIASES)

def bins(v,edges):
    return pd.cut(pd.to_numeric(v,errors="coerce"),edges,include_lowest=True).astype("string").fillna("unknown")

def build_plays(raw,stats,s,year):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate PBP plays")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team","rusher_player_id":"player_id"}))
    m=play_masks(p)
    a=p.loc[m["designed_rush"].fillna(False)&p.player_id.notna()&p.team.notna()&p.opponent_team.notna()].copy()
    b=stats.loc[stats.game_id.isin(s.game_id)&stats.player_id.notna(),["game_id","team","player_id","position"]].drop_duplicates()
    if b.duplicated(["game_id","team","player_id"]).any():raise ValueError("Ambiguous game position")
    a=a.merge(b,on=["game_id","team","player_id"],how="left",validate="many_to_one")
    total=len(a);known=int(a.position.notna().sum())
    a=a.loc[a.position.isin(["RB","HB","FB"])].copy()
    a["yards"]=pd.to_numeric(a.yards_gained,errors="coerce")
    a["epa"]=pd.to_numeric(a.epa,errors="coerce")
    a["success"]=(a.epa>0).astype(float).where(a.epa.notna())
    a["explosive"]=(a.yards>=10).astype(float).where(a.yards.notna())
    a["stuff_avoided"]=(a.yards>0).astype(float).where(a.yards.notna())
    a["down_bin"]=a.down.astype("string").fillna("unknown")
    a["distance_bin"]=bins(a.ydstogo,[-np.inf,1,3,6,10,15,np.inf])
    a["field_bin"]=bins(a.yardline_100,[0,2,5,10,20,40,60,80,100])
    a["lead_bin"]=bins(a.score_differential,[-np.inf,-15,-8,-1,0,7,14,np.inf])
    a["clock_bin"]=bins(a.half_seconds_remaining,[-np.inf,120,300,600,900,1800,np.inf])
    a["direction"]=a.run_location.astype("string").fillna("unknown")
    a["gap"]=a.run_gap.astype("string").fillna("unknown")
    a["shotgun_bin"]=a.shotgun.astype("string").fillna("unknown")
    a["home_bin"]=a.team.eq(a.home_team).astype(str)
    a["down_distance"]=a.down_bin+"_"+a.distance_bin
    a["offense"]=a.season.astype(str)+"_"+a.team
    a["defense"]=a.season.astype(str)+"_"+a.opponent_team
    a=a.merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one")
    a["gameday"]=pd.to_datetime(a.gameday)
    report=dict(season=year,identified_designed_runs=total,position_known=known,rb_runs=len(a),missing_yards=int(a.yards.isna().sum()),missing_epa=int(a.epa.isna().sum()),context_known={k:int(a[k].ne("unknown").sum()) for k in CONTEXT})
    return a[KEY+["game_id","play_id","opponent_team","offense","defense","gameday","position"]+CONTEXT+list(METRICS)],report

def fit_effects(a,target,player_penalty=100.,team_penalty=250.,include_player=True):
    a=a.loc[np.isfinite(a[target])].copy()
    groups=[CONTEXT,["offense","defense"]]+([["player_id"]] if include_player else [])
    penalties=[20.,team_penalty]+([player_penalty] if include_player else [])
    enc=[];blocks=[]
    for cols,p in zip(groups,penalties):
        e=OneHotEncoder(handle_unknown="ignore",dtype=np.float64)
        blocks.append(e.fit_transform(a[cols].astype(str))/np.sqrt(p));enc.append(e)
    X=sparse.hstack(blocks,format="csr")
    model=Ridge(alpha=1.,solver="lsqr",tol=1e-7).fit(X,a[target].to_numpy())
    off=len(enc[0].get_feature_names_out());n_env=len(enc[1].get_feature_names_out())
    team=model.coef_[off:off+n_env]/np.sqrt(team_penalty)
    names=enc[1].get_feature_names_out()
    env=dict(zip(names,team))
    players=dict(zip(enc[2].categories_[0],model.coef_[off+n_env:]/np.sqrt(player_penalty))) if include_player else {}
    return players,env,float(model.intercept_)

def ratings(a,target,penalty=100.):
    g=a.loc[np.isfinite(a[target])].groupby("player_id").agg(n=(target,"size"),raw=(target,"mean"),games=("game_id","nunique"))
    effects,_,mu=fit_effects(a,target,penalty)
    g["adjusted"]=g.index.map(effects).astype(float)
    # Raw centered and shrunk using identical carry-equivalent penalty.
    league=float(a[target].mean())
    g["raw_shrunk"]=(g.raw-league)*g.n/(g.n+penalty)
    g["league_mean"]=league
    return g

def ngs_audit(raw,box,year):
    required={"season","week","season_type","player_position","team_abbr","player_gsis_id","rush_attempts","rush_yards","expected_rush_yards","rush_yards_over_expected"}
    if required-set(raw):raise ValueError("NGS missing "+str(sorted(required-set(raw))))
    a=raw.loc[raw.season_type.eq("REG")&raw.week.gt(0)&raw.player_position.isin(["RB","FB","HB"])].rename(columns={"team_abbr":"team","player_gsis_id":"player_id"}).copy()
    a["team"]=clean_team(a.team)
    if a.duplicated(KEY).any():raise ValueError("Duplicate NGS weekly keys")
    cols=["rush_attempts","rush_yards","expected_rush_yards","rush_yards_over_expected"]
    for k in cols:a[k]=pd.to_numeric(a[k],errors="coerce")
    # Track sources on their native attempt basis; use matched official
    # counts for external comparison and report the excluded mass.
    b=box.loc[box.position.isin(["RB","FB","HB"])&box.carries.gt(0),KEY+["carries","rushing_yards"]]
    if b.duplicated(KEY).any():raise ValueError("Duplicate official weekly keys")
    a=a.merge(b,on=KEY,how="left",validate="one_to_one")
    a["valid"]=a[cols].notna().all(axis=1)&a.rush_attempts.gt(0)&a.rush_attempts.eq(a.carries)&a.rush_yards.eq(a.rushing_yards)&(a.rush_yards-a.expected_rush_yards-a.rush_yards_over_expected).abs().le(1.1)
    v=a.loc[a.valid].copy()
    return v,dict(season=year,ngs_rows=len(a),matched_rows=len(v),ngs_attempts=float(a.rush_attempts.sum()),matched_attempts=float(v.rush_attempts.sum()),official_rb_attempts=float(b.carries.sum()))

def ngs_rates(a):
    if a.empty:return pd.DataFrame(columns=["ngs_n","ryoe","ngs_ypc","expected_ypc"])
    g=a.groupby("player_id")[["rush_attempts","rush_yards","expected_rush_yards","rush_yards_over_expected"]].sum()
    n=g.rush_attempts
    return pd.DataFrame(dict(ngs_n=n,ryoe=g.rush_yards_over_expected/n,ngs_ypc=g.rush_yards/n,expected_ypc=g.expected_rush_yards/n))

def corr(a,b):
    return float(spearmanr(a,b).statistic) if len(a)>=10 and np.std(a)>0 and np.std(b)>0 else None

def comparisons(a,ngs):
    rows=[];pairs=[]
    for year in sorted(a.season.unique()):
        src=a.loc[a.season.eq(year)]
        # Separate nonoverlapping halves using regular-season weeks, not
        # individual carry ordering; partial 2026 still has weeks 10+.
        for label,tr,te,nt,ne in (
            ("half",src.loc[src.week.le(9)],src.loc[src.week.gt(9)],ngs.loc[ngs.season.eq(year)&ngs.week.le(9)],ngs.loc[ngs.season.eq(year)&ngs.week.gt(9)]),
            ("next_year",src,a.loc[a.season.eq(year+1)],ngs.loc[ngs.season.eq(year)],ngs.loc[ngs.season.eq(year+1)])):
            if len(tr)<500 or len(te)<500:continue
            # Independent fits: outcome-side effects are retrospective
            # validation labels, not pregame forecast features.
            nmin=50 if label=="half" else 80
            ta=tr.groupby("player_id").team.agg(lambda x:x.value_counts().index[0])
            tb=te.groupby("player_id").team.agg(lambda x:x.value_counts().index[0])
            nteams_a=tr.groupby("player_id").team.nunique();nteams_b=te.groupby("player_id").team.nunique()
            for target in METRICS:
                f=ratings(tr,target);g=ratings(te,target)
                z=f.join(g,lsuffix="_old",rsuffix="_new",how="inner")
                z=z.loc[z.n_old.ge(nmin)&z.n_new.ge(nmin)].copy()
                z["mover"]=ta.reindex(z.index).ne(tb.reindex(z.index))&nteams_a.reindex(z.index).eq(1)&nteams_b.reindex(z.index).eq(1)
                z=z.join(ngs_rates(nt).add_suffix("_old")).join(ngs_rates(ne).add_suffix("_new"))
                for cohort,h in (("all",z),("movers",z.loc[z.mover]),("stayers",z.loc[~z.mover])):
                    if len(h)<5:continue
                    for predictor in ("raw_old","raw_shrunk_old","adjusted_old"):
                        for outcome in ("raw_new","adjusted_new","ryoe_new") if target=="yards" else ("raw_new","adjusted_new"):
                            v=h[[predictor,outcome]].dropna()
                            if outcome=="ryoe_new":v=v.loc[h.ngs_n_new.reindex(v.index).ge(nmin)]
                            if len(v)<5:continue
                            rows.append(dict(year=int(year),split=label,metric=target,cohort=cohort,predictor=predictor,outcome=outcome,n=len(v),rho=corr(v[predictor],v[outcome])))
                z=z.reset_index();z["year"]=int(year);z["split"]=label;z["metric"]=target;pairs.append(z)
    return pd.DataFrame(rows),pd.concat(pairs,ignore_index=True)

def rank_current(a,ngs,year,names):
    x=a.loc[a.season.eq(year)];out=ratings(x,"yards").rename(columns={"n":"carries","raw":"ypc","adjusted":"adjusted_yards","raw_shrunk":"shrunk_raw_yards"})
    for metric in METRICS[1:]:
        q=ratings(x,metric)
        out=out.join(q[["raw","adjusted"]].rename(columns={"raw":"raw_"+metric,"adjusted":"adjusted_"+metric}))
    # Prior-year history sensitivity, not a fitted forecast or claimed better model.
    two=a.loc[a.season.between(year-1,year)]
    out=out.join(ratings(two,"yards")[["adjusted"]].rename(columns={"adjusted":"two_year_adjusted_yards"}))
    for penalty in (50.,200.):
        out=out.join(ratings(x,"yards",penalty)[["adjusted"]].rename(columns={"adjusted":"adjusted_penalty_"+str(int(penalty))}))
    same_game=x.copy();same_game["offense"]=same_game.game_id+"_"+same_game.team
    game_effect,_,_=fit_effects(same_game,"yards",player_penalty=100.,team_penalty=25.)
    out["same_game_adjusted_yards"]=out.index.map(game_effect).astype(float)
    out=out.join(ngs_rates(ngs.loc[ngs.season.eq(year)]))
    out["team"]=x.groupby("player_id").team.agg(lambda v:",".join(sorted(v.unique())))
    out["name"]=out.index.map(names)
    out["eligible"]=out.carries.ge(100)
    out["rank"]=out.adjusted_yards.where(out.eligible).rank(ascending=False,method="min")
    return out.reset_index().sort_values(["eligible","rank"],ascending=[False,True])

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,default=2026);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/rb_talent");out.mkdir(parents=True,exist_ok=True)
    plays=[];tracking=[];coverage=[];names={}
    for year in range(2018,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        b=normalize_teams(nfl.load_player_stats([year],summary_level="week").to_pandas())
        b=b.loc[b.game_id.isin(s.game_id)].copy();b["team"]=clean_team(b.team)
        namecol=next((k for k in ("player_display_name","player_name") if k in b),None)
        if namecol:names.update(b.dropna(subset=["player_id",namecol]).set_index("player_id")[namecol].to_dict())
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+["home_team"]))).to_pandas()
        p,report=build_plays(raw,b,s,year);plays.append(p)
        try:
            v,report["ngs"]=ngs_audit(nfl.load_nextgen_stats([year],stat_type="rushing").to_pandas(),b,year);tracking.append(v)
        except Exception as e:report["ngs_error"]=str(e)[:300]
        # Schema and coverage audit only: do not combine contact metrics
        # before exact PFR player/game identifiers and definitions are checked.
        try:
            f=nfl.load_pfr_advstats([year],stat_type="rush",summary_level="week").to_pandas()
            report["pfr"]={"rows":len(f),"columns":list(f.columns),"non_null":{k:int(f[k].notna().sum()) for k in f if any(v in k.lower() for v in ("contact","tackle","rush_att","pfr_id","gsis"))}}
        except Exception as e:report["pfr_error"]=str(e)[:300]
        try:
            f=nfl.load_ftn_charting([year]).to_pandas()
            keys=["game_id","play_id"]
            f=f.rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"})
            if not set(keys+["n_defense_box"]).issubset(f):raise ValueError("Incomplete FTN join schema")
            z=f[keys+["n_defense_box"]].copy();k=p[keys].copy()
            for col in keys:
                z[col]=z[col].astype("string").str.replace(r"\.0$","",regex=True);k[col]=k[col].astype("string").str.replace(r"\.0$","",regex=True)
            duplicates=int(z.duplicated(keys,keep=False).sum());z=z.loc[z[keys].notna().all(axis=1)&~z.duplicated(keys,keep=False)]
            j=k.merge(z,on=keys,how="left",validate="one_to_one",indicator=True)
            report["ftn"]={"rows":len(f),"duplicate_key_rows":duplicates,"matched_rb_runs":int(j._merge.eq("both").sum()),"rb_runs_box_known":int(j.n_defense_box.notna().sum())}
        except Exception as e:report["ftn_error"]=str(e)[:300]
        coverage.append(report);print("RB_SOURCE",json.dumps(report),flush=True)
    x=pd.concat(plays,ignore_index=True)
    n=pd.concat(tracking,ignore_index=True) if tracking else pd.DataFrame(columns=KEY+["rush_attempts","rush_yards","expected_rush_yards","rush_yards_over_expected"])
    v,p=comparisons(x,n);r=rank_current(x,n,a.end,names)
    pooled=[]
    for (label,metric),g in p.groupby(["split","metric"]):
        for cohort,h in (("all",g),("movers",g.loc[g.mover])):
            for predictor in ("raw_old","raw_shrunk_old","adjusted_old"):
                for outcome in ("raw_new","adjusted_new","ryoe_new") if metric=="yards" else ("raw_new","adjusted_new"):
                    z=h[["year",predictor,outcome,"ngs_n_new"]].dropna(subset=[predictor,outcome]).copy()
                    if outcome=="ryoe_new":z=z.loc[z.ngs_n_new.ge(50 if label=="half" else 80)]
                    if len(z)<10:continue
                    # Within-year rank centering avoids comparing scoring eras.
                    ranks=z.groupby("year")[[predictor,outcome]].rank(pct=True)-.5
                    pooled.append(dict(split=label,metric=metric,cohort=cohort,predictor=predictor,outcome=outcome,n=len(z),years=int(z.year.nunique()),rho=corr(ranks[predictor],ranks[outcome])))
    pd.DataFrame(pooled).to_csv(out/"pooled_repeatability.csv",index=False)
    print("RB_POOLED",json.dumps([v for v in pooled if v["metric"]=="yards"]),flush=True)
    x.to_parquet(out/"plays.parquet",index=False);n.to_parquet(out/"ngs_matched.parquet",index=False);p.to_parquet(out/"validation_pairs.parquet",index=False);v.to_csv(out/"repeatability.csv",index=False);r.to_csv(out/"rankings.csv",index=False)
    (out/"report.json").write_text(json.dumps({"coverage":coverage,"limitations":["Joint regularized associations, not causal individual talent or isolated offensive line quality. Team-season effects absorb shared offense and scheme, opponent-season effects capture shared opposition. Player and team confounded, especially one dominant back. Fixed 100 carry-equivalent player penalty, 250 team/defense penalty, 20 context penalty; sensitivity 50/200 and same-team-game offense effect (penalty 25), no tuning.","Run direction and gap are observed play labels, not necessarily intended assignments; no direct blocking grades or tracking per play. FTN and PFR schema audit only. NGS weekly qualifying rows, matched exact official rush attempts/yards with expected yards identity tolerance 1.1; missing not zero. PBP analytical designed rushes differ from official carries.","Separate half-season and next-season fits for retrospective repeatability, not forecasts of unseen carry outcomes. Movers defined single team in each slice, minimum 50/80 carries both periods. Outcome-side adjusted effects are retrospective estimates; common scheme and role selection confounding remains. Correlations descriptive, small mover samples; no composite or production rating. 2026 partial season, rank eligible 100 designed rushes."]},indent=2)+"\n")
    print("RB_RANKINGS",r.loc[r.eligible].head(25).to_json(orient="records"),flush=True)
    print("RB_VALIDATION",v.loc[v.metric.eq("yards")&v.split.eq("next_year")&v.cohort.isin(["all","movers"])].to_json(orient="records"),flush=True)
if __name__=="__main__":main()
