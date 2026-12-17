"""Selected score model: exact historical replay then fresh Week 15 shadow inference.

Freeze prior-season training rows; refresh current-season history from the
readiness snapshot and reconcile regulation scoring from freshly retrieved PBP.
No publication, no fantasy predictions or verified live lineup claims.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from chronology_audit import kickoff_utc
from chronological_model_research import safe_weekly_features
from recency_research import history_table
from long_game_benchmark import regulation_labels,COLS,Y
from play_feature_ablation import game_facts,FIELDS
from nfl_edge import build_team_game_stats,configure_cache
from prime_release_candidate import game_forecast

META=["game_id","season","week","gameday","gametime","home_team","away_team","home_score","away_score","neutral","rest_diff"]
SCORECOLS=[side+"_"+c+"_8" for side in ("home","away") for c in ("pf","pa")]

def feature_frame(d,s,tg,f):
    base=safe_weekly_features(d,6)
    hist=history_table(d,s,tg,f)["half3"]
    return base.drop(columns=SCORECOLS).merge(hist,on="game_id",validate="one_to_one")

def fit(d,frame,year):
    z=d[["game_id","season"]+Y+["neutral","rest_diff"]].merge(frame,on="game_id",validate="one_to_one")
    tr=z.loc[z.season.lt(year)]
    if len(tr)<500:raise ValueError("Insufficient training data")
    cols=[c for c in frame if c!="game_id"]+["neutral","rest_diff"]
    use=[c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1]
    m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=1000)).fit(tr[use],tr[Y])
    return m,use,len(tr)

def target_panel(s):
    x=s.copy()
    if x[["home_rest","away_rest","location"]].isna().any().any():raise ValueError("Missing venue or rest metadata")
    x["neutral"]=x.location.astype(str).str.lower().eq("neutral").astype(int)
    x["rest_diff"]=x.home_rest-x.away_rest
    x["home_points"]=np.nan;x["away_points"]=np.nan
    return x[META+Y]

def check_future(target,now):
    if target.empty or target.kickoff.le(now).any():raise ValueError("Shadow snapshot stale: target kickoff already reached")
    if target[["home_score","away_score"]].notna().any().any():raise ValueError("Target already scored")

class Tests(unittest.TestCase):
    def test_target(self):
        s=pd.DataFrame(dict(game_id=["g"],season=[2026],week=[15],gameday=["2026-12-17"],gametime=["20:00"],home_team=["A"],away_team=["B"],home_score=[np.nan],away_score=[np.nan],home_rest=[7],away_rest=[6],location=["Neutral"]))
        x=target_panel(s)
        self.assertEqual(x.neutral.iloc[0],1);self.assertEqual(x.rest_diff.iloc[0],1);self.assertTrue(x[Y].isna().all().all())
        s["kickoff"]=kickoff_utc(s)
        check_future(s,pd.Timestamp("2026-12-17T15:00Z"))
        with self.assertRaises(ValueError):check_future(s,pd.Timestamp("2026-12-18T02:00Z"))

def main():
    root=Path("reports");out=root/"live_score_shadow";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness";b=root/"feature_family_ablation";p=root/"play_feature_ablation"
    paths=[root/"long_game_benchmark/panel.parquet",b/"retrieved_schedule.parquet",b/"retrieved_team_games.parquet",p/"retrieved_facts.parquet",
        root/"recency_research/point_forecasts.parquet",ready/"report.json",ready/"retrieved_schedule.parquet",ready/"eligible_history.parquet",
        ready/"retrieved_team_stats.parquet",ready/"upcoming_games.csv"]
    d,s,tg,f,points=[pd.read_parquet(q) for q in paths[:5]]
    rd=json.loads(paths[5].read_text());fresh,eligible,raw_team=[pd.read_parquet(q) for q in paths[6:9]]
    target_ids=set(pd.read_csv(paths[9]).game_id)
    if not rd["source_ready"]:raise ValueError("Readiness gate failed")
    year,week=int(rd["season"]),int(rd["week"])
    now=pd.Timestamp.now(tz="UTC")
    target=fresh.loc[fresh.game_id.isin(target_ids)].copy()
    check_future(target,now)
    # Only a complete future slate can reproduce the selected weekly cutoff.
    slate=fresh.loc[fresh.game_type.eq("REG")&fresh.season.eq(year)&fresh.week.eq(week)]
    if set(slate.game_id)!=target_ids:raise ValueError("Partial slate: cannot reproduce frozen weekly model")
    if len(target)!=rd["upcoming_games"]:raise ValueError("Target coverage mismatch")
    hist=points.loc[points.model.eq("rich_half3")].copy()
    oldframe=feature_frame(d,s,tg,f)
    model,use,train=fit(d,oldframe,year)
    old=d.loc[d.season.eq(year),["game_id","neutral","rest_diff"]].merge(oldframe,on="game_id",validate="one_to_one")
    pred=np.maximum(0,model.predict(old[use]))
    replay=old[["game_id"]].assign(ph=pred[:,0],pa=pred[:,1]).merge(hist[["game_id","ph","pa"]],on="game_id",suffixes=("","_old"),validate="one_to_one")
    if len(replay)!=len(old):raise ValueError("Historical replay coverage mismatch")
    np.testing.assert_allclose(replay[["ph","pa"]],replay[["ph_old","pa_old"]],rtol=1e-8,atol=1e-8)
    current=eligible.loc[eligible.season.eq(year)].copy()
    if current.empty or not set(d.loc[d.season.eq(year),"game_id"])<=set(current.game_id):
        raise ValueError("Fresh current-season history does not cover frozen panel")
    configure_cache(Path(".nfl_cache"))
    raw=nfl.load_pbp([year]).select(list(dict.fromkeys(FIELDS+COLS))).to_pandas()
    raw=raw.loc[raw.game_id.isin(current.game_id)&raw.season_type.eq("REG")]
    labels,ledger=regulation_labels(raw,current)
    if set(labels.game_id)!=set(current.game_id):raise ValueError("Fresh regulation score ledger incomplete")
    reg=current.merge(labels[["game_id"]+Y],on="game_id",validate="one_to_one")
    reg["neutral"]=reg.location.astype(str).str.lower().eq("neutral").astype(int)
    reg["rest_diff"]=reg.home_rest-reg.away_rest
    if reg[["neutral","rest_diff"]].isna().any().any():raise ValueError("Missing historical venue/rest")
    j=d.loc[d.season.eq(year),["game_id"]+Y].merge(reg[["game_id"]+Y],on="game_id",suffixes=("","_fresh"),validate="one_to_one")
    for k in Y:np.testing.assert_array_equal(j[k],j[k+"_fresh"])
    newtg=build_team_game_stats(raw_team.loc[raw_team.game_id.isin(current.game_id)],current)
    newf=game_facts(raw)
    if set(newtg.game_id)!=set(current.game_id) or set(newf.game_id)!=set(current.game_id):raise ValueError("Fresh feature coverage")
    # Prior-season model fitting and historical error distribution remain frozen.
    # Refresh only current-year evidence. Future target rows contain no outcomes.
    ss=pd.concat([s.loc[s.season.lt(year)],current.drop(columns="kickoff",errors="ignore"),target.drop(columns="kickoff",errors="ignore")],ignore_index=True)
    tt=pd.concat([tg.loc[~tg.game_id.isin(set(s.loc[s.season.ge(year),"game_id"]))],newtg],ignore_index=True)
    ff=pd.concat([f.loc[~f.game_id.isin(set(s.loc[s.season.ge(year),"game_id"]))],newf],ignore_index=True)
    dd=pd.concat([d.loc[d.season.lt(year),META+Y],reg[META+Y],target_panel(target)],ignore_index=True)
    frame=feature_frame(dd,ss,tt,ff)
    test=dd.loc[dd.game_id.isin(target_ids),["game_id","season","week","home_team","away_team","neutral","rest_diff"]].merge(frame,on="game_id",validate="one_to_one")
    if len(test)!=len(target) or test[use].isna().any().any():raise ValueError("Incomplete live features")
    pp=np.maximum(0,model.predict(test[use]))
    test["ph"]=pp[:,0];test["pa"]=pp[:,1]
    ot=d[["game_id","season","home_points","away_points","home_score","away_score"]].merge(hist[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    results=[]
    for r in test.itertuples(index=False):
        score=game_forecast(r,hist,ot)
        results.append(dict(game_id=r.game_id,home_team=r.home_team,away_team=r.away_team,regulation_home=float(r.ph),regulation_away=float(r.pa),**score))
    check_future(target,pd.Timestamp.now(tz="UTC"))
    report=dict(mode="prospective_score_shadow",publication_allowed=False,season=year,week=week,
        readiness_retrieved_at=rd["retrieved_at_utc"],generated_at=pd.Timestamp.now(tz="UTC").isoformat(),
        model="rich_half3_empirical_era_local",training_games=train,replay_games=len(replay),current_history_games=len(current),ledger=ledger,
        games=results,sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in paths},
        limitations=["Selected score model exact historical replay, frozen prior-season training, fresh current-year regulation ledger and efficiency evidence; prior-season residuals and OT increments remain frozen.",
         "No target outcomes or market lines used. Schedule time is not independently verified actual kickoff. PBP retrieval timestamp not vendor release timestamp.",
         "No current injury/QB/lineup/weather overlay; fantasy inference not implemented, no production publication. Prospective outcomes must be evaluated later."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    test[["game_id"]+use+["ph","pa"]].to_parquet(out/"score_features.parquet",index=False)
    raw.to_parquet(out/"current_pbp.parquet",index=False)
    print("LIVE_SCORE_SHADOW",json.dumps({k:v for k,v in report.items() if k not in ("sha256","limitations")}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
