"""Grade immutable prospective Week 15 shadows once actual results are released.

No model training, no forecast mutation, no scheduled polling. A pending
slate is a legitimate result. Never grade incomplete games as zero.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
from snapshot_loader import player_stats,team_stats
from schedule_loader import load_nflverse_schedules
from nfl_edge import normalize_schedule
from chronology_audit import kickoff_utc
from player_usage_research import prepare,audit_source,ANON
from data_contract import normalize_teams

KEY=["game_id","team","player_id"]
ROLES={"QB","RB","WR","TE"}

def eligible(slate,s,now):
    x=slate.merge(s,on="game_id",suffixes=("_frozen",""),how="left",indicator=True,validate="one_to_one")
    if not x._merge.eq("both").all():raise ValueError("Missing scheduled matchup")
    for k in ("home_team","away_team"):
        if not x[k].eq(x[k+"_frozen"]).all():raise ValueError("Schedule identity changed")
    # Require both scores and conservative seven-hour release buffer.
    # A schedule with a score is not an independently certified final.
    ready=x.home_score.notna()&x.away_score.notna()&x.kickoff.le(now-pd.Timedelta(hours=7))
    return x.loc[ready].copy(),x.loc[~ready,"game_id"].tolist()

def score_games(games,done):
    rows=[];truth=done.set_index("game_id")
    for g in games:
        if g["game_id"] not in truth.index:continue
        y=truth.loc[g["game_id"]];s=g["score"]
        h,a=float(y.home_score),float(y.away_score)
        win=np.array([h>a,h==a,h<a],float)
        p=np.array([s["home_win"],s["tie"],s["away_win"]],float)
        rows.append(dict(game_id=g["game_id"],actual_home=h,actual_away=a,pred_home=s["home_mean"],pred_away=s["away_mean"],
           score_mae=float((abs(s["home_mean"]-h)+abs(s["away_mean"]-a))/2),
           margin_error=abs(s["margin_mean"]-(h-a)),total_error=abs(s["total_mean"]-(h+a)),
           brier=float(np.sum((p-win)**2)),winner_correct=int(np.argmax(p)==np.argmax(win)),
           margin_covered=bool(s["margin_p10"]<=h-a<=s["margin_p90"]),total_covered=bool(s["total_p10"]<=h+a<=s["total_p90"])))
    return rows

def grade_players(games,done,raw,conditional):
    raw=normalize_teams(raw)
    raw=raw.loc[raw.game_id.isin(done.game_id)].copy()
    raw=raw.loc[raw.player_id.notna()&raw.player_id.astype("string").str.strip().ne("").fillna(False)]
    raw["player_id"]=raw.player_id.astype(str)
    raw["fantasy_points_ppr"]=pd.to_numeric(raw.fantasy_points_ppr,errors="coerce")
    if raw.duplicated(KEY).any() or not np.isfinite(raw.fantasy_points_ppr).all():raise ValueError("Invalid fantasy truth")
    actual=raw.set_index(KEY).fantasy_points_ppr.to_dict()
    c=conditional.set_index(KEY).scenario_ppr.to_dict()
    ot=done.set_index("game_id").overtime.to_dict()
    rows=[]
    for g in games:
        if g["game_id"] not in ot:continue
        for p in g["fantasy"]:
            key=(g["game_id"],p["team"],p["player_id"]);y=float(actual.get(key,0.))
            pred=float(p["point_ppr"]);alt=float(c[key]);d=p["distribution"]
            comparable=d["scope"]=="full_game" or (pd.notna(ot[key[0]]) and float(ot[key[0]])==0)
            rows.append(dict(game_id=key[0],team=key[1],player_id=key[2],position=p["position"],prior_active=p["prior_active"],
               actual=y,recorded_box=key in actual,baseline=pred,conditional=alt,baseline_ae=abs(pred-y),conditional_ae=abs(alt-y),
               distribution_comparable=bool(comparable),covered80=bool(d["p10"]<=y<=d["p90"]) if comparable else None,
               brier10=(d["prob_at_least_10"]-int(y>=10))**2 if comparable else None,
               brier20=(d["prob_at_least_20"]-int(y>=20))**2 if comparable else None))
    keys={tuple(r[k] for k in KEY) for r in rows}
    a=raw.loc[raw.position.isin(ROLES)].copy()
    a["omitted"]=[k not in keys for k in a[KEY].itertuples(index=False,name=None)]
    a["positive_ppr"]=a.fantasy_points_ppr.clip(lower=0)
    coverage=dict(actual_skill_rows=len(a),omitted_rows=int(a.omitted.sum()),positive_points=float(a.positive_ppr.sum()),
        omitted_positive_points=float(a.loc[a.omitted,"positive_ppr"].sum()))
    return pd.DataFrame(rows),coverage

def summaries(x):
    result=[]
    if x.empty:return result
    for cohort,a in (("all",x),("prior5",x.loc[x.prior_active])):
        for role,b in [("ALL",a)]+[(k,a.loc[a.position.eq(k)]) for k in sorted(ROLES)]:
            if b.empty:continue
            d=b.loc[b.distribution_comparable]
            result.append(dict(cohort=cohort,position=role,n=len(b),baseline_mae=float(b.baseline_ae.mean()),
                conditional_mae=float(b.conditional_ae.mean()),delta=float((b.conditional_ae-b.baseline_ae).mean()),
                distribution_n=len(d),coverage80=float(d.covered80.mean()) if len(d) else None,
                brier10=float(d.brier10.mean()) if len(d) else None,brier20=float(d.brier20.mean()) if len(d) else None))
    return result

class Tests(unittest.TestCase):
    def test_pending(self):
        s=pd.DataFrame(dict(game_id=["g"],home_team=["H"],away_team=["A"],kickoff=pd.to_datetime(["2026-12-18T01:00Z"]),home_score=[21.],away_score=[10.]))
        a=s[["game_id","home_team","away_team"]]
        d,p=eligible(a,s,pd.Timestamp("2026-12-18T02:00Z"));self.assertTrue(d.empty);self.assertEqual(p,["g"])
        d,p=eligible(a,s,pd.Timestamp("2026-12-18T09:00Z"));self.assertEqual(len(d),1);self.assertEqual(p,[])

def main():
    root=Path("reports");out=root/"prospective_grade";out.mkdir(parents=True,exist_ok=True)
    payload=root/"prime_live_payload";sensitivity=root/"roster_sensitivity"
    mp=payload/"manifest.json";cp=sensitivity/"conditional_ppr.parquet";rp=sensitivity/"report.json"
    m=json.loads(mp.read_text());r=json.loads(rp.read_text())
    yr,wk=int(m["season"]),int(m["week"])
    if (r["season"],r["week"])!=(yr,wk):raise ValueError("Mixed forecast vintages")
    paths=[mp,cp,rp]+[payload/g["file"] for g in m["matchups"]]
    games=[json.loads(f.read_text()) for f in paths[3:]]
    c=pd.read_parquet(cp)
    slate=pd.DataFrame(m["matchups"])
    if len(games)!=m["games"] or len(c)!=m["players"] or c.duplicated(KEY).any():raise ValueError("Forecast coverage")
    for g in games:
        if max(pd.Timestamp(g["generated_at"]),pd.Timestamp(r["generated_at"]))>=pd.Timestamp(g["kickoff"]):raise ValueError("Forecast not pregame")
    now=pd.Timestamp.now(tz="UTC")
    s=normalize_schedule(load_nflverse_schedules([yr]).to_pandas());s["kickoff"]=kickoff_utc(s)
    done,pending=eligible(slate,s,now)
    report=dict(mode="prospective_grading",publication_allowed=False,season=yr,week=wk,checked_at=now.isoformat(),
       eligible_games=len(done),pending_games=pending,graded_games=0,player_rows=0,game_metrics=None,player_metrics=[],coverage=None,
       frozen_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
       limitations=["Seven-hour buffer and both scoreboard values are a conservative result-release proxy, not independently certified final status.",
        "Candidate missing box means zero recorded PPR only after complete reconciled game boxes. Missed players separately audited.",
        "Conditional exclusions hypothetical, no recalibration after kickoff. QB full-game and other regulation ranges scored only on compatible outcomes. Small slate is not proof of improvement."])
    if len(done):
        raw=player_stats([yr]).to_pandas();team=team_stats([yr]).to_pandas()
        p=prepare(raw,done,out);_,audit=audit_source(p,team,done)
        if any((a["absolute_difference"] or 0)>0 for a in audit):raise ValueError("Unreconciled final usage")
        if p.player_id.eq(ANON).any():raise ValueError("Anonymous truth rows require review")
        gx=pd.DataFrame(score_games(games,done));px,coverage=grade_players(games,done,raw,c)
        if len(gx)!=len(done) or px.empty:raise ValueError("Incomplete grade")
        gx.to_csv(out/"game_grades.csv",index=False);px.to_parquet(out/"player_grades.parquet",index=False)
        report.update(graded_games=len(gx),player_rows=len(px),game_metrics={k:float(gx[k].mean()) for k in ("score_mae","margin_error","total_error","brier","winner_correct","margin_covered","total_covered")},
           player_metrics=summaries(px),coverage=coverage)
    report["status"]="graded" if len(done) else "awaiting_results"
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PROSPECTIVE_GRADE",json.dumps({k:v for k,v in report.items() if k not in ("frozen_sha256","limitations")}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
