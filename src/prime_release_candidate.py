"""Frozen PRIME research release candidate; historical shadow payloads only.

Route forecast products explicitly rather than claim one unified distribution.
No live publication, no model fitting, no outcome fields in exported payload.
"""
from pathlib import Path
import hashlib,json,unittest
import numpy as np
import pandas as pd
from advanced_game_tournament import distribution
from final_score_research import ot_kernel,extend,compress

SCHEMA="prime-matchup-research-v1"
KEY=["game_id","team","player_id"]
ROUTING={"game":"rich_half3_empirical_era_local","fantasy_point":"component",
 "fantasy_distribution":{"QB":"blend75_empirical_local","RB":"phase36_integrated","WR":"phase36_integrated","TE":"phase36_integrated"},
 "joint_scenario":"phase36_integrated","historical_attempts":4096,"high_resolution_attempts":10000}
LIMITATIONS=["Historical shadow output, not a current prediction or production release.",
 "Point forecasts and marginal distributions are separate products; their means need not agree.",
 "Integrated distributions represent regulation only, with empirical terminal transitions and approximate fumble attribution. They are not calibrated full-game OT player distributions.",
 "QB standalone distribution includes full-game scoring; integrated RB/WR/TE ranges represent regulation. Do not combine different products into joint probabilities.",
 "Candidate universe is prior usage based; absent players are not automatically zero projections. Recent injury/depth-chart coverage remains incomplete.",
 "No prospective holdout, no market profitability claim, no live data refresh. Joint multivariate superiority not established."]

def finite(x):
    if not np.isfinite(x):raise ValueError("Nonfinite forecast")
    return float(x)

def prob(x):
    x=finite(x)
    if not 0<=x<=1:raise ValueError("Invalid probability")
    return x

def quantile(a,w,q):
    i=np.argsort(a);c=np.cumsum(w[i])
    return int(a[i[min(np.searchsorted(c,q),len(a)-1)]])

def game_forecast(r,history,hist):
    h=history.loc[history.season.between(r.season-3,r.season-1)]
    if len(h)<250:raise ValueError("Insufficient prior residual history")
    a,w=distribution(r,h,True)
    inc,ip=ot_kernel(hist,r.season,r.ph-r.pa,"era_local")
    a,w=extend(a,w,inc,ip)
    m=a[:,0]-a[:,1];t=a.sum(1)
    home=prob(w[m>0].sum());tie=prob(w[m==0].sum());away=prob(w[m<0].sum())
    if not np.isclose(home+tie+away,1):raise ValueError("Score mass")
    return dict(model=ROUTING["game"],scope="full_game_empirical_ot_score_kernel",
      home_mean=finite(w@a[:,0]),away_mean=finite(w@a[:,1]),home_win=home,tie=tie,away_win=away,
      margin_mean=finite(w@m),total_mean=finite(w@t),margin_p10=quantile(m,w,.1),margin_p90=quantile(m,w,.9),
      total_p10=quantile(t,w,.1),total_p90=quantile(t,w,.9))

def forecast_player(r):
    integrated=r.position!="QB"
    if integrated:
        mean,lo,hi,p10,p20=r.pred,r.p10,r.p90,r.prob10,r.prob20
        scope="regulation_only"
    else:
        mean,lo,hi,p10,p20=r.m_mean,r.m_p10,r.m_p90,r.m_prob10,r.m_prob20
        scope="full_game"
    if lo>hi:raise ValueError("Inverted interval")
    p10,p20=prob(p10),prob(p20)
    if p20>p10+1e-9:raise ValueError("Nonmonotone thresholds")
    return dict(player_id=str(r.player_id),team=str(r.team),position=str(r.position),prior_active=bool(r.active),
        point_model="component",point_ppr=finite(r.component),distribution_model=ROUTING["fantasy_distribution"][r.position],
        distribution_scope=scope,distribution_mean=finite(mean),p10=finite(lo),p90=finite(hi),prob_at_least_10=p10,prob_at_least_20=p20)

def build(points,panel,players,marginal,audit):
    h=points.loc[points.model.eq("rich_half3")].copy()
    if h.game_id.duplicated().any():raise ValueError("Duplicate score anchor")
    hist=panel[["game_id","season","home_points","away_points","home_score","away_score"]].merge(h[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    if audit.game_id.duplicated().any() or not audit.matched.all():raise ValueError("Invalid path audit")
    if audit.td_geometry_mismatch.sum() or audit.td_points_exceed_score.sum():raise ValueError("Geometry audit failure")
    g=h.loc[h.game_id.isin(audit.game_id)].copy()
    # Team identifiers taken from the pinned schedule/panel, not inferred.
    g=g.drop(columns=["home_team","away_team"],errors="ignore").merge(panel[["game_id","home_team","away_team"]],on="game_id",validate="one_to_one")
    if len(g)!=len(audit):raise ValueError("Game coverage")
    b=marginal.loc[marginal.anchor.eq("blend75")&marginal.model.eq("empirical_local"),KEY+["mean","p10","p90","prob10","prob20"]]
    b=b.rename(columns={k:"m_"+k for k in b if k not in KEY})
    # No selection based on realized overtime or observed outcomes. All
    # candidate rows in the integrated artifact are exported.
    p=players.merge(b,on=KEY,how="left",validate="one_to_one",indicator=True)
    if not p._merge.eq("both").all():raise ValueError("Missing marginal candidate")
    if set(p.game_id)!=set(g.game_id):raise ValueError("Player game coverage")
    by={k:v for k,v in p.groupby("game_id",sort=False)}
    au=audit.set_index("game_id")
    result=[]
    for r in g.sort_values(["season","week","game_id"]).itertuples(index=False):
        q=by[r.game_id]
        if not set(q.team)<={r.home_team,r.away_team}:raise ValueError("Player team mismatch")
        if not q.position.isin(ROUTING["fantasy_distribution"]).all():raise ValueError("Unknown position")
        z=au.loc[r.game_id]
        result.append(dict(schema=SCHEMA,mode="historical_shadow",game_id=r.game_id,season=int(r.season),week=int(r.week),
            home_team=r.home_team,away_team=r.away_team,score=game_forecast(r,h,hist),
            fantasy=[forecast_player(v) for v in q.sort_values(["team","position","player_id"]).itertuples(index=False)],
            simulation=dict(model=ROUTING["joint_scenario"],scope="regulation_only",attempts=4096,valid=int(z.paths),
                unsupported_off_td=int(z.unsupported_off_td),unsupported_fumbles=int(z.unsupported_fumbles),joint_path_artifact_available=False),
            warnings=LIMITATIONS))
    return result

class Tests(unittest.TestCase):
    def test_probability(self):
        self.assertEqual(prob(.4),.4)
        with self.assertRaises(ValueError):prob(1.1)
    def test_quantile(self):
        self.assertEqual(quantile(np.array([3,7,10]),np.array([.2,.6,.2]),.5),7)

def main():
    root=Path("reports");out=root/"prime_release_candidate";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"recency_research/point_forecasts.parquet",root/"long_game_benchmark/panel.parquet",
           root/"recent_integrated_validation/player_scores.parquet",root/"ppr_distribution/distribution_predictions.parquet",
           root/"recent_integrated_validation/path_audit.csv",root/"final_bridge_validation/report.json"]
    points,panel,players,marginal=[pd.read_parquet(f) for f in paths[:4]]
    audit=pd.read_csv(paths[4]);report=json.loads(paths[5].read_text())
    if report["audit"]["games"]!=len(audit):raise ValueError("Final bridge cohort mismatch")
    games=build(points,panel,players,marginal,audit)
    for g in games:
        (out/(g["game_id"]+".json")).write_text(json.dumps(g,allow_nan=False,separators=(",",":"))+"\n")
    manifest=dict(schema=SCHEMA,mode="historical_shadow",routing=ROUTING,limitations=LIMITATIONS,
       games=len(games),players=sum(len(g["fantasy"]) for g in games),seasons=sorted({g["season"] for g in games}),
       source_runs={"point_score":49711189109,"historical_panel":49700140194,"marginal":50060691380,"integrated":50090909504,"final_bridge":50102403068},
       sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
       game_ids=[g["game_id"] for g in games])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print("RELEASE_CANDIDATE",json.dumps({k:manifest[k] for k in ["schema","mode","games","players","seasons","routing"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
