"""Feature-family ablation with release-gated boxscore features.

Research only. Current retrieved data vintage; no claim of historical publication.
Use identical folds, base state, target, and empirical error history for all candidates.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from chronological_model_research import safe_weekly_features,point_folds,grade
from advanced_game_tournament import matched_summary
from long_game_benchmark import KEY
from nfl_edge import configure_cache,load_data,normalize_schedule,build_team_game_stats,rolling_weights

FAMILIES={
    "epa":["off_pass_epa_db","off_rush_epa_att","def_pass_epa_db_allowed","def_rush_epa_att_allowed"],
    "yards":["off_pass_yd_db","off_rush_yd_att","def_pass_yd_db_allowed","def_rush_yd_att_allowed"],
    "accuracy":["off_completion_rate","off_cpoe","def_completion_rate_allowed","def_cpoe_allowed"],
    "first_downs":["off_pass_fd_rate","off_rush_fd_rate","def_pass_fd_rate_allowed","def_rush_fd_rate_allowed"],
    "pressure":["off_sack_rate","def_sack_rate_allowed"],
    "turnovers":["off_turnover_rate","def_turnover_rate_forced"],
    "pace":["off_pass_rate","off_plays","def_pass_rate_faced","def_plays_faced"],
}
METRICS=list(dict.fromkeys(c for v in FAMILIES.values() for c in v))
# Explicitly require raw columns rather than silently treating absent columns as zero.
REQUIRED=[("attempts",),("completions",),("passing_yards",),("sack_yards_lost",),("passing_epa",),
          ("sacks_suffered","sacks"),("passing_first_downs",),("passing_interceptions","interceptions"),
          ("carries",),("rushing_yards",),("rushing_epa",),("rushing_first_downs",),
          ("rushing_fumbles_lost",),("sack_fumbles_lost",),("receiving_fumbles_lost",)]

def released_features(tg,schedule,targets,delay=6,cutoff_hours=1):
    """Historical stats from strictly earlier released games, 8-game window.
    Denominator-weighted rates; three usable observations required per feature.
    A missing rate remains missing until training-fold imputation.
    """
    s=schedule.copy();s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    x=tg.merge(s[["game_id","kickoff"]],on="game_id",validate="many_to_one")
    if x.duplicated(["game_id","team"]).any():raise ValueError("Duplicate team rows")
    if not set(METRICS)<=set(x):raise ValueError("Missing team metrics")
    x=x.sort_values(["kickoff","game_id"])
    for c in METRICS:
        x["w_"+c]=pd.to_numeric(rolling_weights(c,x),errors="coerce")
    groups={t:g for t,g in x.groupby("team")}
    g=targets[["game_id","home_team","away_team"]].merge(s[["game_id","kickoff"]],on="game_id",validate="one_to_one")
    if len(g)!=len(targets):raise ValueError("Missing target schedule")
    rows=[]
    for r in g.itertuples(index=False):
        cut=r.kickoff-pd.Timedelta(hours=cutoff_hours+delay)
        row={"game_id":r.game_id}
        for side,team in (("home",r.home_team),("away",r.away_team)):
            t=groups.get(team,x.iloc[:0])
            h=t.loc[t.kickoff.lt(cut)].tail(8)
            a=h[METRICS].to_numpy(float)
            w=h[["w_"+c for c in METRICS]].to_numpy(float)
            ok=np.isfinite(a)&np.isfinite(w)&(w>0)
            num=np.where(ok,a*w,0).sum(axis=0);den=np.where(ok,w,0).sum(axis=0)
            value=np.divide(num,den,out=np.full(len(METRICS),np.nan),where=(den>0)&(ok.sum(axis=0)>=3))
            for c,v in zip(METRICS,value):row[side+"_"+c]=v
        rows.append(row)
    return pd.DataFrame(rows)

def feature_sets(base,extra):
    out={"compact":base}
    def columns(fams):
        return [side+"_"+c for side in ("home","away") for fam in fams for c in FAMILIES[fam]]
    def add(fams):
        return base.merge(extra[["game_id"]+columns(fams)],on="game_id",validate="one_to_one")
    for fam in FAMILIES:
        out["plus_"+fam]=add([fam])
    out["plus_all"]=add(list(FAMILIES))
    # Predeclared combinations and drop-one ablations, no 2026-guided choice.
    out["plus_efficiency"]=add(["epa","yards","first_downs"])
    out["plus_disruption"]=add(["pressure","turnovers"])
    for fam in FAMILIES:
        out["drop_"+fam]=add([x for x in FAMILIES if x!=fam])
    return out

def select_prior(x,minimum=250):
    """Choose a single full distribution variant by previous 3 OOS seasons only."""
    rows=[]
    for yr in sorted(x.season.unique()):
        h=x.loc[x.season.between(yr-3,yr-1)].copy()
        if h.empty:continue
        h["loss"]=h.margin_crps+h.total_crps
        coverage=h.groupby("model").game_id.size()
        eligible=coverage.loc[coverage.eq(coverage.max())&coverage.ge(minimum)].index
        if not len(eligible):continue
        rank=h.loc[h.model.isin(eligible)].groupby("model").loss.mean().sort_values(kind="stable")
        pick=rank.index[0]
        z=x.loc[x.season.eq(yr)&x.model.eq(pick)].copy()
        z["selected_model"]=pick;z["model"]="prior_feature_selector";rows.append(z)
    return pd.concat(rows,ignore_index=True) if rows else x.iloc[:0].copy()

class TestFeatureAblation(unittest.TestCase):
    def test_prior_selector(self):
        rows=[]
        for y in (2023,2024,2025):
            for name in ("a","b"):
                rows.append(dict(season=y,game_id=str(y),model=name,margin_crps=1 if (name=="a")== (y<2025) else 10,total_crps=1))
        x=pd.DataFrame(rows)
        z=select_prior(x,minimum=1)
        self.assertEqual(z.loc[z.season.eq(2025),"selected_model"].iloc[0],"a")
    def test_release(self):
        dates=["2020-09-01","2020-09-02","2020-09-03","2020-09-04","2020-09-04"]
        s=pd.DataFrame({"game_id":list("abcde"),"gameday":dates,"gametime":["13:00"]*4+["18:00"],"home_team":["A"]*5,"away_team":["B"]*5})
        # synthetic games test cutoff, not plausible NFL scheduling
        rows=[]
        for i,g in enumerate(s.game_id):
            for t in ("A","B"):
                r={"game_id":g,"team":t}
                r.update({c:float(i+1) for c in METRICS})
                for c in ("off_dropbacks","off_carries","off_attempts","def_dropbacks","def_carries","def_attempts","off_plays","def_plays_faced"):r[c]=10.
                rows.append(r)
        tg=pd.DataFrame(rows)
        a=released_features(tg,s,s).set_index("game_id")
        tg.loc[tg.game_id.eq("d"),"off_pass_epa_db"]=100.
        b=released_features(tg,s,s).set_index("game_id")
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.loc["e","home_off_pass_epa_db"],2.)
    def test_family_contract(self):
        self.assertEqual(len(METRICS),len(set(METRICS)))
        self.assertFalse(set(METRICS)&{"home_score","away_score","target_margin","target_total"})

def main():
    out=Path("reports/feature_family_ablation");out.mkdir(parents=True,exist_ok=True)
    d=pd.read_parquet("reports/long_game_benchmark/panel.parquet")
    configure_cache(Path(".nfl_cache"))
    stats,s=load_data(list(range(2010,2027)));s=normalize_schedule(s)
    s=s.loc[s.home_score.notna()&s.away_score.notna()&(s.season.lt(2026)|s.week.lt(15))]
    for aliases in REQUIRED:
        if not any(c in stats for c in aliases):raise ValueError("Missing source column: "+str(aliases))
    if d.game_id.duplicated().any() or not set(d.game_id)<=set(s.game_id):raise ValueError("Panel/schedule mismatch")
    # Fail closed if source scores or scheduled times changed since archived panel.
    compare=["game_id","home_score","away_score","gameday","gametime"]
    a=d[compare].sort_values("game_id").reset_index(drop=True)
    b=s.loc[s.game_id.isin(d.game_id),compare].sort_values("game_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    tg=build_team_game_stats(stats.loc[stats.game_id.isin(s.game_id)],s)
    if set(tg.game_id)!=set(s.game_id):raise ValueError("Incomplete team stats")
    for path,frame in ((out/"retrieved_team_games.parquet",tg),(out/"retrieved_schedule.parquet",s)):
        frame.to_parquet(path,index=False)
    base=safe_weekly_features(d,6);extra=released_features(tg,s,d,6)
    coverage={c:float(extra[c].notna().mean()) for c in extra if c!="game_id"}
    # Fail rather than let a silently missing entire feature family masquerade as a test.
    for fam,metrics in FAMILIES.items():
        if not any(coverage[side+"_"+c]>.5 for c in metrics for side in ("home","away")):raise ValueError("Insufficient family coverage: "+fam)
    sets=feature_sets(base,extra)
    p,t=point_folds(d,sets);x=grade(p);selected=select_prior(x)
    x=pd.concat([x,selected],ignore_index=True)
    r=matched_summary(x,"compact")
    # Drop-one comparisons: each variant vs full model, common games only.
    drops=matched_summary(x.loc[x.model.str.startswith(("drop_","plus_all"))],"plus_all")
    x.to_parquet(out/"distribution_scores.parquet",index=False)
    p.to_parquet(out/"point_forecasts.parquet",index=False)
    extra.to_parquet(out/"feature_values.parquet",index=False)
    t.to_csv(out/"fit_runtime.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    pd.DataFrame(drops).to_csv(out/"drop_one_comparisons.csv",index=False)
    choices=selected[["season","selected_model"]].drop_duplicates().to_dict("records") if len(selected) else []
    result=dict(results=r,drop_one=drops,choices=choices,coverage=coverage,
      retrieved_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
      snapshots={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("retrieved_*.parquet")},
      limitations=["Compact release-gated weekly 6h base chosen after completed chronology experiment; fixed before inspecting feature-family results. Additional rolling features use game-specific cutoffs, so timing and information increments are not perfectly isolated. Boxscore families are separately reconstructed with assumed 6h release and 1h cutoff; not certified historical source vintages.",
      "No actual play-by-play success rate, explosive play, red-zone, pressure tracking, weather or QB inputs in this study. First-down rate and sack rate are explicitly named proxies, not success or pressure rates.",
      "Predeclared additions and drop-one tests, annual folds, previous OOS error histories. Selector uses prior OOS seasons only. Multiple comparisons are exploratory; no pristine 2026 holdout or prospective claims.",
      "No production changes. Full-model drop-one comparisons use unconditional full as reference; compare local variants separately before interpretation."])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("FEATURE_FAMILY_RESULTS",json.dumps(r),flush=True)
    print("FEATURE_FAMILY_CHOICES",json.dumps(choices),flush=True)
    print("FEATURE_FAMILY_COVERAGE",json.dumps(coverage),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
