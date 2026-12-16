"""Recency and regularization sensitivity on pinned historical artifacts.
Research only: all historical folds previously examined.
"""
from pathlib import Path
import json,time,hashlib,unittest
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from chronology_audit import kickoff_utc
from chronological_model_research import safe_weekly_features,grade
from long_game_benchmark import KEY,Y
from advanced_game_tournament import matched_summary
from feature_family_ablation import select_prior,FAMILIES as BOX,rolling_weights
from combined_feature_tournament import cols

RULES={"fixed3":(3,None),"fixed5":(5,None),"fixed8":(8,None),"fixed12":(12,None),"fixed16":(16,None),
       "half3":(32,3),"half5":(32,5),"half8":(32,8),"half12":(32,12)}
def recency(n,rule):
    window,half=RULES[rule]
    age=np.arange(n-1,-1,-1)
    return (age<window)* (np.ones(n) if half is None else np.power(.5,age/half))

def weighted(values,opportunities,rule,min_games=3):
    a=np.asarray(values,float);den=np.asarray(opportunities,float)
    if a.shape!=den.shape or a.ndim!=2:raise ValueError("Invalid history arrays")
    w=recency(len(a),rule)[:,None]*den
    ok=np.isfinite(a)&np.isfinite(w)&(w>0)
    d=np.where(ok,w,0).sum(axis=0);num=np.where(ok,a*w,0).sum(axis=0)
    return np.divide(num,d,out=np.full(a.shape[1],np.nan),where=(d>0)&(ok.sum(axis=0)>=min_games))

def history_table(d,s,tg,f):
    s=s.copy();s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    if not set(d.game_id)<=set(s.game_id):raise ValueError("Missing games")
    compare=["game_id","home_score","away_score","gameday","gametime"]
    pd.testing.assert_frame_equal(d[compare].sort_values("game_id").reset_index(drop=True),s.loc[s.game_id.isin(d.game_id),compare].sort_values("game_id").reset_index(drop=True),check_dtype=False)
    # Only regulation scores from the matched panel. Efficiency can use
    # full-schedule history. Explicit team/game rows retain each denominator.
    score=pd.concat([d[["game_id","home_team","home_points","away_points"]].rename(columns={"home_team":"team","home_points":"pf","away_points":"pa"}),d[["game_id","away_team","away_points","home_points"]].rename(columns={"away_team":"team","away_points":"pf","home_points":"pa"})])
    bcols=BOX["yards"]
    tg=tg.copy()
    for c in bcols:tg["w_"+c]=pd.to_numeric(rolling_weights(c,tg),errors="coerce")
    facts=f.loc[f.metric.isin(["pass_epa","rush_epa"])].copy()
    if facts.duplicated(["game_id","team","metric"]).any():raise ValueError("Duplicate EPA facts")
    p=[]
    for direction,teamcol in (("off","team"),("def","opponent_team")):
        a=facts.rename(columns={teamcol:"t"})
        for metric in ("pass_epa","rush_epa"):
            z=a.loc[a.metric.eq(metric),["game_id","t","numerator","denominator"]].copy()
            c=direction+"_"+metric+"_raw";z[c]=z.numerator/z.denominator.replace(0,np.nan)
            p.append(z.rename(columns={"t":"team","denominator":"w_"+c})[["game_id","team",c,"w_"+c]])
    pc=[direction+"_"+metric+"_raw" for direction in ("off","def") for metric in ("pass_epa","rush_epa")]
    x=tg[["game_id","team"]+bcols+["w_"+c for c in bcols]].copy()
    for z in p:x=x.merge(z,on=["game_id","team"],how="left",validate="one_to_one")
    x=x.merge(score,on=["game_id","team"],how="left",validate="one_to_one")
    x=x.merge(s[["game_id","kickoff","season","week"]],on="game_id",validate="many_to_one")
    groups={t:g.sort_values(["kickoff","game_id"]) for t,g in x.groupby("team")}
    output={k:[] for k in RULES}
    output.update({"off3_def8":[],"off8_def3":[]})
    features=bcols+pc
    for (yr,wk),g in d.groupby(["season","week"],sort=True):
        cut=s.loc[s.season.eq(yr)&s.week.eq(wk),"kickoff"].min()-pd.Timedelta(hours=7)
        for r in g.itertuples(index=False):
            rows={rule:{"game_id":r.game_id} for rule in output}
            for side,team in (("home",r.home_team),("away",r.away_team)):
                h=groups[team];h=h.loc[h.kickoff.lt(cut)&h.season.ge(yr-1)&((h.season<yr)|(h.season.eq(yr)&h.week.lt(wk)))].tail(32)
                # Ages count all prior team games, not only observed stats.
                a=h[features].to_numpy(float);w=h[["w_"+c for c in features]].to_numpy(float)
                sh=h.loc[h.pf.notna()&h.pa.notna(),["pf","pa"]].to_numpy(float)
                for rule in RULES:
                    vals=weighted(a,w,rule);sc=weighted(sh,np.ones_like(sh),rule,1)
                    rows[rule].update({side+"_"+c:v for c,v in zip(features,vals)})
                    rows[rule].update({side+"_pf_8":sc[0],side+"_pa_8":sc[1]})
                for rule,off,de in (("off3_def8","half3","half8"),("off8_def3","half8","half3")):
                    rows[rule].update({side+"_"+c:rows[off if c.startswith("off_") else de][side+"_"+c] for c in features})
                    rows[rule].update({side+"_pf_8":rows[off][side+"_pf_8"],side+"_pa_8":rows[de][side+"_pa_8"]})
            for k in output:output[k].append(rows[k])
    return {k:pd.DataFrame(v) for k,v in output.items()}

def fit_variants(d,variants):
    rows=[];timing=[]
    for name,(frame,alpha) in variants.items():
        z=d[KEY+Y+["neutral","rest_diff"]].merge(frame,on="game_id",validate="one_to_one")
        if len(z)!=len(d):raise ValueError("Mismatched feature coverage")
        features=[c for c in frame if c!="game_id"]+["neutral","rest_diff"]
        for yr in range(2013,2027):
            tr=z.loc[z.season.lt(yr)];te=z.loc[z.season.eq(yr)]
            if len(tr)<500 or te.empty:continue
            use=[c for c in features if tr[c].notna().sum()>=30 and tr[c].nunique()>1]
            t=time.perf_counter();m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=alpha)).fit(tr[use],tr[Y])
            pred=np.maximum(0,m.predict(te[use]));g=te[KEY+Y].copy()
            g["model"]=name;g["ph"]=pred[:,0];g["pa"]=pred[:,1];rows.append(g)
            timing.append(dict(model=name,season=yr,seconds=time.perf_counter()-t,features=len(use)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(timing)
class Tests(unittest.TestCase):
    def test_weights(self):
        self.assertAlmostEqual(recency(4,"half3")[0],.5)
        np.testing.assert_array_equal(recency(5,"fixed3"),[0,0,1,1,1])
    def test_weighted(self):
        a=np.array([[1.],[2.],[3.],[4.]])
        self.assertAlmostEqual(weighted(a,np.ones_like(a),"fixed3")[0],3.)
        self.assertGreater(weighted(a,np.ones_like(a),"half3")[0],2.5)
        self.assertTrue(np.isnan(weighted(a[:2],np.ones_like(a[:2]),"fixed3")[0]))
    def test_missing(self):
        a=np.array([[1.],[np.nan],[3.]])
        self.assertTrue(np.isnan(weighted(a,np.ones_like(a),"fixed3")[0]))
def main():
    root=Path("reports");out=root/"recency_research";out.mkdir(parents=True,exist_ok=True)
    bp=root/"feature_family_ablation";pp=root/"play_feature_ablation";cp=root/"combined_feature_tournament"
    d=pd.read_parquet(root/"long_game_benchmark/panel.parquet")
    s=pd.read_parquet(bp/"retrieved_schedule.parquet")
    tg=pd.read_parquet(bp/"retrieved_team_games.parquet");f=pd.read_parquet(pp/"retrieved_facts.parquet")
    base=safe_weekly_features(d,6)
    archives=[pd.read_parquet(p/"feature_values.parquet") for p in (bp,pp)]
    for a in archives:
        if a.game_id.duplicated().any() or set(a.game_id)!=set(d.game_id):raise ValueError("Archive coverage mismatch")
    old=archives[0].merge(archives[1],on="game_id",validate="one_to_one")
    rich=base.merge(old[["game_id"]+cols(["yards"],[("raw","epa")])],on="game_id",validate="one_to_one")
    candidates={}
    # Factorial control: same original inputs and same estimator, three penalties.
    for alpha in (100,300,1000):
        candidates[f"compact_a{alpha}"]=(base,alpha)
        candidates[f"original_rich_a{alpha}"]=(rich,alpha)
    hist=history_table(d,s,tg,f)
    scorecols=[side+"_"+c+"_8" for side in ("home","away") for c in ("pf","pa")]
    for rule,h in hist.items():
        if set(h.game_id)!=set(d.game_id) or h.game_id.duplicated().any():raise ValueError("Recency coverage mismatch")
        changed=base.drop(columns=scorecols).merge(h,on="game_id",validate="one_to_one")
        core=changed[base.columns]
        candidates["score_"+rule]=(core,1000)
        candidates["rich_"+rule]=(changed,1000)
        # Hold score-history features fixed to isolate efficiency recency.
        candidates["efficiency_"+rule]=(base.merge(h.drop(columns=scorecols),on="game_id",validate="one_to_one"),1000)
    p,t=fit_variants(d,candidates)
    # Exact regression check: prior alpha1000 rich and compact alpha100 forecasts.
    oldp=pd.read_parquet(cp/"point_forecasts.parquet")
    for name,ref in (("compact_a100","compact"),("original_rich_a1000","combined_yards_epa_1000")):
        a=p.loc[p.model.eq(name)].set_index("game_id").sort_index()
        b=oldp.loc[oldp.model.eq(ref)].set_index("game_id").sort_index()
        if not a.index.equals(b.index):raise ValueError("Control mismatch")
        np.testing.assert_allclose(a[["ph","pa"]],b[["ph","pa"]],rtol=1e-8,atol=1e-8)
    x=grade(p);selected=select_prior(x);x=pd.concat([x,selected],ignore_index=True)
    r=matched_summary(x,"compact_a100")
    # Direct matched comparisons against equally regularized compact.
    strong=matched_summary(x,"compact_a1000")
    p.to_parquet(out/"point_forecasts.parquet",index=False);x.to_parquet(out/"distribution_scores.parquet",index=False)
    t.to_csv(out/"fit_runtime.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    pd.DataFrame(strong).to_csv(out/"vs_strong_compact.csv",index=False)
    choice=selected[["season","selected_model"]].drop_duplicates().to_dict("records")
    report=dict(results=r,vs_strong_compact=strong,choices=choice,rule_definitions=RULES,
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [bp/"retrieved_schedule.parquet",bp/"retrieved_team_games.parquet",pp/"retrieved_facts.parquet",cp/"point_forecasts.parquet"]},
        limitations=["All historical periods previously examined; prospective confirmation required.",
        "New recency variants use common earliest-week cutoff minus 7h and current/prior season only; original rich uses distinct game-specific box cutoff and prior-season .2 play weights. Fixed8 is a new matched-window control, not an exact original rich replication.",
        "Exponential weighting by games ago, capped at 32 and previous season; minimum 3 observed efficiency games; raw defense production allowed. Offense/defense asymmetric half-lives are fixed research choices.",
        "Score recency replaces long 8-game scoring feature; short 3-game anchor and dynamic ratings fixed. Strong penalty on whole model; not separately optimized.",
        "No historical source vintages or actual publication timestamps. No production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RECENCY_RESULTS",json.dumps(r),flush=True);print("RECENCY_STRONG",json.dumps(strong),flush=True);print("RECENCY_CHOICES",json.dumps(choice),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
