"""Matched interaction tests: do offensive strengths exploit opposing weaknesses?
Research only; use pinned pregame feature artifacts and annual forward folds.
Interactions are standardized within training folds and shrink separately.
"""
from pathlib import Path
import json,time,hashlib,unittest
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from chronological_model_research import safe_weekly_features,grade
from long_game_benchmark import KEY,Y
from advanced_game_tournament import matched_summary
from feature_family_ablation import select_prior
from combined_feature_tournament import cols
from recency_research import history_table

# Directional pairs: offense on one side, production allowed by the opponent.
EFF=[("off_pass_yd_db","def_pass_yd_db_allowed"),
     ("off_rush_yd_att","def_rush_yd_att_allowed"),
     ("off_pass_epa_raw","def_pass_epa_raw"),
     ("off_rush_epa_raw","def_rush_epa_raw")]
STYLE=[("off_pass_rate","def_pass_rate_faced"),
       ("off_pass_rate","def_pass_epa_raw"),
       ("off_pass_rate","def_rush_epa_raw"),
       ("off_pass_epa_raw","def_sack_rate_allowed"),
       ("off_pass_rate","def_sack_rate_allowed")]
SITUATION=[("off_neutral_epa_raw","def_neutral_epa_raw"),
           ("off_early_epa_raw","def_early_epa_raw"),
           ("off_third_conversion_raw","def_third_conversion_raw"),
           ("off_explosive_pass_adj","def_explosive_pass_adj"),
           ("off_explosive_rush_adj","def_explosive_rush_adj")]
def expand(pairs):
    return [(side+"_"+a,other+"_"+b) for side,other in (("home","away"),("away","home")) for a,b in pairs]
def transform(tr,te,features,pairs):
    use=[c for c in features if tr[c].notna().sum()>=30 and tr[c].nunique()>1]
    if not use:raise ValueError("Empty training design")
    imp=SimpleImputer(strategy="median").fit(tr[use])
    a=imp.transform(tr[use]);b=imp.transform(te[use])
    scale=StandardScaler().fit(a);a=scale.transform(a);b=scale.transform(b)
    idx={c:i for i,c in enumerate(use)}
    valid=[(x,y) for x,y in pairs if x in idx and y in idx]
    if pairs and not valid:raise ValueError("No usable interactions")
    if not valid:return a,b,np.empty((len(a),0)),np.empty((len(b),0)),len(use)
    # Main effects are retained. Products are mean-centered and scaled using
    # training observations only, with no use of the held-out target or features.
    ia=np.column_stack([a[:,idx[x]]*a[:,idx[y]] for x,y in valid])
    ib=np.column_stack([b[:,idx[x]]*b[:,idx[y]] for x,y in valid])
    sc=StandardScaler().fit(ia)
    return a,b,sc.transform(ia),sc.transform(ib),len(use)
def design(d,base,extra,pairs):
    feat=list(dict.fromkeys([c for pair in pairs for c in pair]))
    missing=set(feat)-set(extra)
    if missing:raise ValueError("Missing matchup fields "+str(missing))
    return d[KEY+Y+["neutral","rest_diff"]].merge(base,on="game_id",validate="one_to_one").merge(extra[["game_id"]+feat],on="game_id",validate="one_to_one")
def fit_design(data,pairs,label,alpha=1000.):
    features=[c for c in data if c not in KEY+Y]
    rows=[];timing=[]
    for yr in range(2013,2027):
        tr=data.loc[data.season.lt(yr)];te=data.loc[data.season.eq(yr)]
        if len(tr)<500 or te.empty:continue
        a,b,ia,ib,n=transform(tr,te,features,pairs)
        for penalty in (None,1000.,3000.,10000.):
            name=label+("_additive" if penalty is None else "_interaction_"+str(int(penalty)))
            # A rescaled product column yields the requested independent
            # interaction penalty while preserving the main-effect ridge alpha.
            k=0 if penalty is None else np.sqrt(alpha/penalty)
            x=a if penalty is None else np.column_stack([a,k*ia])
            z=b if penalty is None else np.column_stack([b,k*ib])
            t=time.perf_counter()
            p=np.maximum(0,Ridge(alpha=alpha).fit(x,tr[Y]).predict(z))
            g=te[KEY+Y].copy();g["model"]=name;g["ph"]=p[:,0];g["pa"]=p[:,1];rows.append(g)
            timing.append(dict(model=name,season=yr,seconds=time.perf_counter()-t,main_features=n,interaction_features=0 if penalty is None else ia.shape[1]))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(timing)
def exact_points(path,labels):
    x=pd.read_parquet(path);x=x.loc[x.model.isin(labels)].copy()
    if set(x.model)!=set(labels) or x.duplicated(["game_id","model"]).any():raise ValueError("Missing archived controls")
    return x
class Tests(unittest.TestCase):
    def test_training_only(self):
        tr=pd.DataFrame({"a":np.arange(40.),"b":np.arange(40.)[::-1]})
        te=pd.DataFrame({"a":[2.,3.],"b":[3.,2.]})
        x,z,ia,ib,n=transform(tr,te,["a","b"],[("a","b")])
        te.loc[1,"a"]=1e6
        x2,z2,ia2,ib2,n2=transform(tr,te,["a","b"],[("a","b")])
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(ia,ia2)
        np.testing.assert_array_equal(ib[0],ib2[0])
        self.assertAlmostEqual(float(ia.mean()),0)
    def test_direction(self):
        self.assertEqual(expand([("off","def")]),[("home_off","away_def"),("away_off","home_def")])
    def test_penalty_scaling(self):
        a=np.arange(40.,dtype=float).reshape(-1,1);p=np.sin(a)
        y=a[:,0]+p[:,0]
        def coef(penalty):
            k=np.sqrt(1000./penalty);m=Ridge(alpha=1000).fit(np.column_stack([a,k*p]),y)
            return abs(m.coef_[1]*k)
        self.assertLess(coef(10000),coef(1000))
def main():
    root=Path("reports");out=root/"matchup_interactions";out.mkdir(parents=True,exist_ok=True)
    bp=root/"feature_family_ablation";pp=root/"play_feature_ablation";rp=root/"recency_research"
    d=pd.read_parquet(root/"long_game_benchmark/panel.parquet")
    base=safe_weekly_features(d,6)
    b=pd.read_parquet(bp/"feature_values.parquet");p=pd.read_parquet(pp/"feature_values.parquet")
    for x in (base,b,p):
        if x.game_id.duplicated().any() or set(x.game_id)!=set(d.game_id):raise ValueError("Artifact coverage mismatch")
    extra=b.merge(p,on="game_id",validate="one_to_one")
    # A separate, release-gated recency design reproduces the latest rich
    # half3 candidate's main effects. No new recency rule is selected here.
    s=pd.read_parquet(bp/"retrieved_schedule.parquet")
    tg=pd.read_parquet(bp/"retrieved_team_games.parquet")
    f=pd.read_parquet(pp/"retrieved_facts.parquet")
    h=history_table(d,s,tg,f)["half3"]
    scorecols=[side+"_"+c+"_8" for side in ("home","away") for c in ("pf","pa")]
    recent_base=base.drop(columns=scorecols).merge(h[["game_id"]+scorecols],on="game_id",validate="one_to_one")
    recent_extra=h.drop(columns=scorecols)
    specs=[("eff",base,extra,EFF),("style",base,extra,EFF+STYLE),
           ("situational",base,extra,EFF+SITUATION),
           ("full",base,extra,EFF+STYLE+SITUATION),
           ("recent_eff",recent_base,recent_extra,EFF)]
    frames=[];times=[]
    for label,core,ext,pairs in specs:
        expanded=expand(pairs);data=design(d,core,ext,expanded)
        if len(data)!=len(d):raise ValueError("Design coverage mismatch")
        a,t=fit_design(data,expanded,label);frames.append(a);times.append(t)
    ref=exact_points(rp/"point_forecasts.parquet",["compact_a100","compact_a1000","original_rich_a1000","rich_half3"])
    points=pd.concat(frames+[ref],ignore_index=True)
    # With the exact same main effects and regularization, additive controls
    # should replicate archived predictions, independent of column order.
    for name,old in (("eff_additive","original_rich_a1000"),("recent_eff_additive","rich_half3")):
        a=points.loc[points.model.eq(name)].set_index("game_id").sort_index()
        b=points.loc[points.model.eq(old)].set_index("game_id").sort_index()
        if not a.index.equals(b.index):raise ValueError("Regression coverage mismatch")
        np.testing.assert_allclose(a[["ph","pa"]],b[["ph","pa"]],rtol=1e-8,atol=1e-8)
    x=grade(points)
    if x.duplicated(["game_id","model"]).any():raise ValueError("Duplicate forecasts")
    selected=select_prior(x);x=pd.concat([x,selected],ignore_index=True)
    r=matched_summary(x,"compact_a1000")
    # Most important comparison: incremental effect of nonlinear matchup
    # terms vs an identical additive main-effect model, separately by residual rule.
    pairwise=[]
    for label,_,_,_ in specs:
        for local in (False,True):
            suffix="_local" if local else ""
            names=[label+"_additive"+suffix]+[label+"_interaction_"+str(k)+suffix for k in (1000,3000,10000)]
            sub=x.loc[x.model.isin(names)]
            for row in matched_summary(sub,names[0]):
                row["reference"]=names[0];pairwise.append(row)
    points.to_parquet(out/"point_forecasts.parquet",index=False);x.to_parquet(out/"distribution_scores.parquet",index=False)
    pd.concat(times,ignore_index=True).to_csv(out/"fit_runtime.csv",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(pairwise).to_csv(out/"matched_increment.csv",index=False)
    choices=selected[["season","selected_model"]].drop_duplicates().to_dict("records")
    result=dict(results=r,increment=pairwise,choices=choices,
      input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [bp/"feature_values.parquet",pp/"feature_values.parquet",rp/"point_forecasts.parquet",bp/"retrieved_team_games.parquet",pp/"retrieved_facts.parquet"]},
      limitations=["Previously inspected retrospective seasons; nominal intervals not multiplicity corrected.",
      "Interaction products measure predictive nonadditivity, not causal scheme exploitation. Pass rate is a broad style proxy; no actual man/zone, blitz or formation matchup test here.",
      "Same additive main effects and annual training folds; training-only imputation and scaling; separate penalties 1000/3000/10000 for interaction coefficients.",
      "Raw defense production allowed, adjusted explosives are descriptive ratings. Existing mixed-cutoff source artifacts vs separate release-gated recent design; no true source vintages.",
      "Regulation distribution targets only; no production changes."])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("MATCHUP_RESULTS",json.dumps(r),flush=True);print("MATCHUP_INCREMENT",json.dumps(pairwise),flush=True);print("MATCHUP_CHOICES",json.dumps(choices),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
