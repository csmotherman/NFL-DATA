"""Regulation play-level feature ablation, using predeclared football definitions.
Research only: current corrected play-by-play, assumed release times.
"""
from pathlib import Path
import json,hashlib,unittest,time
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_join_audit import play_masks
from data_contract import normalize_teams
from chronology_audit import kickoff_utc
from chronological_model_research import safe_weekly_features,point_folds,grade
from advanced_game_tournament import matched_summary
from feature_family_ablation import select_prior
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

FIELDS="game_id play_id qtr season_type posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id complete_pass down field_goal_attempt epa yards_gained yardline_100 score_differential half_seconds_remaining qb_hit third_down_converted".split()
FAMILIES={
    "success":["success","pass_success","rush_success"],
    "explosives":["explosive_pass","explosive_rush"],
    "red_zone":["rz_epa","rz_success"],
    "situational":["neutral_epa","early_epa","third_conversion"],
    "disruption":["qb_hit","sack"],
    "epa":["pass_epa","rush_epa"],
}
METRICS=[c for v in FAMILIES.values() for c in v]

def game_facts(p):
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.qtr.between(1,4)&p.team.notna()&p.opponent_team.notna()].copy()
    m=play_masks(p)
    def v(c):
        x=pd.to_numeric(p[c],errors="coerce");return x.where(np.isfinite(x))
    def flag(c):
        x=v(c);return x.where(x.isin([0,1]))
    def threshold(c,k):
        x=v(c);return x.ge(k).astype(float).where(x.notna())
    ep=v("epa");success=ep.gt(0).astype(float).where(ep.notna())
    scr=m["scrimmage"];drop=m["dropback"];rush=m["designed_rush"]
    rz=scr&v("yardline_100").between(1,20)
    neutral=scr&v("score_differential").abs().le(7)&v("half_seconds_remaining").gt(120)
    specs={"success":(scr,success),"pass_success":(drop,success),"rush_success":(rush,success),
        "explosive_pass":(drop,threshold("yards_gained",20)),"explosive_rush":(rush,threshold("yards_gained",10)),
        "rz_epa":(rz,ep),"rz_success":(rz,success),"neutral_epa":(neutral,ep),
        "early_epa":(scr&v("down").isin([1,2]),ep),"third_conversion":(m["third_down"],flag("third_down_converted")),
        "qb_hit":(drop,flag("qb_hit")),"sack":(drop,flag("sack")),"pass_epa":(drop,ep),"rush_epa":(rush,ep)}
    out=[]
    for name,(mask,value) in specs.items():
        x=p.loc[mask.fillna(False),["game_id","team","opponent_team"]].copy()
        x["value"]=value.loc[x.index]
        z=x.groupby(["game_id","team","opponent_team"],observed=True).value.agg(
            eligible="size",denominator="count",numerator=lambda q:q.sum(min_count=1)).reset_index()
        z["metric"]=name;out.append(z)
    return pd.concat(out,ignore_index=True)

def estimates(f,teams,alpha=8.):
    """Same weighted evidence for raw and adjusted rates. Defense = allowed."""
    n=len(teams);idx={t:i for i,t in enumerate(teams)}
    f=f.loc[f.denominator.gt(0)&f.numerator.notna()].copy()
    if f.empty:return np.full(2*n,np.nan),np.full(2*n,np.nan)
    o=f.team.map(idx).to_numpy(int);d=f.opponent_team.map(idx).to_numpy(int)+n
    den=f.denominator.to_numpy(float);num=f.numerator.to_numpy(float)
    w=den*f.recency.to_numpy(float);y=num/den;mean=float(np.average(y,weights=w))
    X=np.zeros((len(f),2*n));X[np.arange(len(f)),o]=1;X[np.arange(len(f)),d]=1
    observed=X.T@den;weighted=X.T@w
    raw=np.divide(X.T@(w*y),weighted,out=np.full(2*n,np.nan),where=weighted>0)
    w=w/w.mean()
    coef=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(2*n),X.T@(w*(y-mean)))
    adj=mean+coef
    raw[observed<30]=np.nan;adj[observed<30]=np.nan
    return raw,adj

def weekly_table(f,s,panel,delay=6):
    s=s.copy();s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Invalid schedule")
    f=f.merge(s[["game_id","season","week","kickoff"]],on="game_id",validate="many_to_one")
    teams=sorted(set(s.home_team)|set(s.away_team));n=len(teams);idx={t:i for i,t in enumerate(teams)}
    target=panel.merge(s[["game_id","kickoff"]],on="game_id",validate="one_to_one")
    if len(target)!=len(panel):raise ValueError("Target schedule missing")
    rows=[]
    for (yr,wk),g in target.groupby(["season","week"],sort=True):
        # Full-schedule earliest weekly kickoff, not just selected target games.
        cut=s.loc[s.season.eq(yr)&s.week.eq(wk),"kickoff"].min()-pd.Timedelta(hours=delay+1)
        h=f.loc[f.kickoff.lt(cut)&f.season.ge(yr-1)&((f.season<yr)|(f.season.eq(yr)&f.week.lt(wk)))].copy()
        h["recency"]=np.where(h.season.eq(yr),1.,.2)
        pred={}
        for metric in METRICS:
            pred[metric]=estimates(h.loc[h.metric.eq(metric)],teams)
        for r in g.itertuples(index=False):
            row={"game_id":r.game_id}
            for side,team in (("home",r.home_team),("away",r.away_team)):
                for metric,(raw,adj) in pred.items():
                    for direction,offset in (("off",0),("def",n)):
                        i=idx[team]+offset
                        row[f"{side}_{direction}_{metric}_raw"]=raw[i]
                        row[f"{side}_{direction}_{metric}_adj"]=adj[i]
            rows.append(row)
    return pd.DataFrame(rows)

def variants(base,extra):
    out={"compact":base}
    for kind in ("raw","adj"):
        def add(names):
            cols=[f"{side}_{direction}_{metric}_{kind}" for side in ("home","away") for direction in ("off","def") for name in names for metric in FAMILIES[name]]
            return base.merge(extra[["game_id"]+cols],on="game_id",validate="one_to_one")
        for fam in FAMILIES:out[kind+"_"+fam]=add([fam])
        out[kind+"_all"]=add(list(FAMILIES))
        out[kind+"_core"]=add(["epa","success","explosives"])
    return out

class Tests(unittest.TestCase):
    def test_shrinkage_and_missing(self):
        f=pd.DataFrame({"team":["A","B"],"opponent_team":["B","A"],"denominator":[100.,100.],"numerator":[80.,20.],"recency":[1.,1.]})
        raw,adj=estimates(f,["A","B","C"])
        self.assertAlmostEqual(raw[0],.8);self.assertAlmostEqual(raw[4],.8)
        self.assertTrue(.5<adj[0]<.8);self.assertTrue(np.isnan(adj[2]))
    def test_no_future_week(self):
        s=pd.DataFrame({"game_id":["a","b"],"season":[2020]*2,"week":[1,2],"gameday":["2020-09-14"]*2,"gametime":["13:00","18:00"],"home_team":["A","A"],"away_team":["B","B"]})
        f=pd.DataFrame({"game_id":["a"],"team":["A"],"opponent_team":["B"],"denominator":[100.],"numerator":[80.],"metric":["success"]})
        x=weekly_table(f,s,s.drop(columns=["gameday","gametime"]))
        self.assertTrue(x.home_off_success_raw.isna().all())

def main():
    out=Path("reports/play_feature_ablation");out.mkdir(parents=True,exist_ok=True)
    configure_cache(Path(".nfl_cache"))
    d=pd.read_parquet("reports/long_game_benchmark/panel.parquet")
    s=normalize_schedule(load_nflverse_schedules(list(range(2010,2027))).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()&(s.season.lt(2026)|s.week.lt(15))]
    if not set(d.game_id)<=set(s.game_id):raise ValueError("Missing target games")
    compare=["game_id","home_score","away_score","gameday","gametime"]
    pd.testing.assert_frame_equal(d[compare].sort_values("game_id").reset_index(drop=True),s.loc[s.game_id.isin(d.game_id),compare].sort_values("game_id").reset_index(drop=True),check_dtype=False)
    frames=[];source=[]
    for yr,g in s.groupby("season"):
        p=nfl.load_pbp([int(yr)]).select(FIELDS).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(g.game_id)]
        f=game_facts(p);frames.append(f)
        expected=pd.concat([g[["game_id","home_team"]].rename(columns={"home_team":"team"}),g[["game_id","away_team"]].rename(columns={"away_team":"team"})])
        actual=f.loc[f.metric.eq("success"),["game_id","team"]]
        if set(map(tuple,expected.to_numpy()))!=set(map(tuple,actual.to_numpy())):raise ValueError("Team game coverage mismatch")
        summary=dict(season=int(yr),games=len(g),plays=len(p),facts=len(f),coverage={k:float(z.denominator.sum()/z.eligible.sum()) for k,z in f.groupby("metric")})
        source.append(summary);print("PLAY_SOURCE",json.dumps(summary),flush=True)
    f=pd.concat(frames,ignore_index=True);f.to_parquet(out/"retrieved_facts.parquet",index=False)
    s.to_parquet(out/"retrieved_schedule.parquet",index=False)
    extra=weekly_table(f,s,d);base=safe_weekly_features(d,6)
    coverage={c:float(extra[c].notna().mean()) for c in extra if c!="game_id"}
    if any(max(coverage[f"home_off_{m}_{kind}"] for m in metrics)<.5 for metrics in FAMILIES.values() for kind in ("raw","adj")):raise ValueError("Insufficient family coverage")
    p,t=point_folds(d,variants(base,extra));x=grade(p)
    selected=select_prior(x);x=pd.concat([x,selected],ignore_index=True)
    r=matched_summary(x,"compact")
    x.to_parquet(out/"distribution_scores.parquet",index=False);p.to_parquet(out/"point_forecasts.parquet",index=False)
    extra.to_parquet(out/"feature_values.parquet",index=False);t.to_csv(out/"fit_runtime.csv",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    choices=selected[["season","selected_model"]].drop_duplicates().to_dict("records") if len(selected) else []
    report=dict(results=r,choices=choices,coverage=coverage,source=source,
        snapshots={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("retrieved_*.parquet")},
        limitations=["Regulation scrimmage play masks, EPA>0 success, dropback>=20 yards and designed rush>=10 explosive, red-zone EPA/success per play not trip TD conversion.",
        "QB hits and sacks are not tracking-based pressure. Raw and adjusted ratings use identical current/prior season weighted opportunities, prior season weight .2, minimum 30 observed opportunities; ridge shrinkage alpha 8.",
        "Weekly earliest kickoff cutoff minus one hour and assumed six-hour release; current corrected source, not actual archived vintages. No outcome-based feature choice for each annual fold; 2026 exploratory.",
        "Independent comparison against compact scoring base. No claim of increment over box-score winners until combined experiment is run."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PLAY_FEATURE_RESULTS",json.dumps(r),flush=True);print("PLAY_FEATURE_CHOICES",json.dumps(choices),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
