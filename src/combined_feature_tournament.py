"""Combined football feature tournament and prior-only distribution pooling.
Research only; 2026 and earlier periods are repeatedly examined, not untouched.
Uses immutable artifacts from the completed box-score and play-level studies.
"""
from pathlib import Path
import json,time,unittest,hashlib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from chronological_model_research import safe_weekly_features,grade
from long_game_benchmark import KEY,Y,scores
from advanced_game_tournament import distribution,cdf_pair,observation_cdf,learn_weights,matched_summary
from feature_family_ablation import FAMILIES as BOX,select_prior
from play_feature_ablation import FAMILIES as PLAY

# Fixed candidate groupings motivated by completed exploratory results.
# Earlier results informed these definitions; no pristine retrospective test.
COMBOS={
    "efficiency":(["epa","yards","first_downs"],[]),
    "situational":(["first_downs"],[("raw","situational")]),
    "yards_explosive":(["yards"],[("adj","explosives")]),
    "epa_success":(["epa"],[("raw","success")]),
    "yards_epa":(["yards"],[("raw","epa")]),
    "balanced":(["yards","first_downs"],[("raw","epa"),("raw","situational")]),
    "adjusted":(["yards","first_downs"],[("adj","success"),("adj","explosives")]),
}
POOL_NAMES=["compact","box_yards","box_first_downs","box_efficiency",
            "play_raw_epa","play_raw_situational","play_raw_success","play_adj_explosives"]
def cols(b,p):
    box=[side+"_"+c for side in ("home","away") for fam in b for c in BOX[fam]]
    play=[f"{side}_{direction}_{m}_{kind}" for side in ("home","away") for direction in ("off","def") for kind,fam in p for m in PLAY[fam]]
    return box+play
def aligned(d,x):
    if x.game_id.duplicated().any() or set(d.game_id)!=set(x.game_id):
        raise ValueError("Artifact game coverage mismatch")
    return x.set_index("game_id").loc[d.game_id].reset_index()
def points(d,base,extra):
    data=d[KEY+Y+["neutral","rest_diff"]].merge(base,on="game_id",validate="one_to_one").merge(extra,on="game_id",validate="one_to_one")
    core=[c for c in base if c!="game_id"]+["neutral","rest_diff"]
    rows=[];times=[]
    for name,(b,p) in COMBOS.items():
        for alpha in (100.,300.,1000.):
            label=f"combined_{name}_{int(alpha)}"
            for yr in range(2013,2027):
                tr=data.loc[data.season.lt(yr)];te=data.loc[data.season.eq(yr)]
                if len(tr)<500 or te.empty:continue
                use=list(dict.fromkeys(c for c in core+cols(b,p) if tr[c].notna().sum()>=30 and tr[c].nunique()>1))
                start=time.perf_counter()
                # Stronger penalty applies to the whole combined model, not
                # just incremental features. Keep fixed comparisons explicit.
                fit=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=alpha))
                fit.fit(tr[use],tr[Y]);q=np.maximum(0,fit.predict(te[use]))
                times.append(dict(model=label,season=yr,seconds=time.perf_counter()-start,features=len(use)))
                z=te[KEY+Y].copy();z["model"]=label;z["ph"]=q[:,0];z["pa"]=q[:,1];rows.append(z)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(times)
def archived_points(path,mapping):
    p=pd.read_parquet(path)
    p=p.loc[p.model.isin(mapping)].copy();p.model=p.model.map(mapping)
    if set(p.model)!=set(mapping.values()):raise ValueError("Missing archived candidates")
    if p.duplicated(["game_id","model"]).any():raise ValueError("Duplicate point forecast")
    return p
def pool(points,names):
    """Small fixed pools; learn convex CRPS weights on previous OOS seasons.
    Entire joint home/away supports are mixed; no independent marginal drawing.
    """
    rows=[];weights=[];history={}
    for yr in sorted(points.season.unique()):
        current=points.loc[points.season.eq(yr)&points.model.isin(names)]
        if current.empty:continue
        hist={name:points.loc[points.model.eq(name)&points.season.between(yr-3,yr-1)] for name in names}
        if any(len(h)<250 for h in hist.values()):continue
        n=len(names);G=np.zeros((n,n));b=np.zeros(n);count=0
        prev=[v for y,v in history.items() if yr-3<=y<yr]
        train=sum(v[2] for v in prev)
        learned=None
        if train>=250:
            learned=learn_weights(sum(v[0] for v in prev)/train,sum(v[1] for v in prev)/train,.25)
        equal=np.full(n,1/n)
        options={"small_equal_pool":equal}
        # Conservative shrinkage to equal weights rather than hard winner.
        if learned is not None:options["small_learned_pool"]=.5*learned+.5*equal
        for label,w in options.items():
            for name,q in zip(names,w):weights.append(dict(season=int(yr),pool=label,model=name,weight=float(q),train_games=train))
        for gid,g in current.groupby("game_id",sort=False):
            if set(g.model)!=set(names) or len(g)!=n:raise ValueError("Unmatched pool support")
            r=g.set_index("model").loc[names]
            if r[Y].nunique().max()!=1:raise ValueError("Inconsistent truth")
            supports=[distribution(v,hist[name],False) for name,v in zip(names,r.itertuples())]
            a=np.vstack([v[0] for v in supports]);f=np.stack([cdf_pair(v,w) for v,w in supports])
            h,away=r.iloc[0][Y];obs=observation_cdf(h,away)
            G+=f@f.T;b+=f@obs;count+=1
            for label,w in options.items():
                prob=np.concatenate([q*v[1] for q,v in zip(w,supports)]);prob/=prob.sum()
                rows.append(dict(game_id=gid,season=int(yr),week=int(r.week.iloc[0]),model=label,**scores(a,prob,h,away)))
        history[yr]=(G,b,count)
    return pd.DataFrame(rows),pd.DataFrame(weights)
class Tests(unittest.TestCase):
    def test_columns(self):
        for b,p in COMBOS.values():
            c=cols(b,p);self.assertEqual(len(c),len(set(c)))
            self.assertFalse(set(c)&set(Y))
    def test_alignment(self):
        d=pd.DataFrame({"game_id":["b","a"]});x=pd.DataFrame({"game_id":["a","b"],"f":[1,2]})
        self.assertEqual(aligned(d,x).f.tolist(),[2,1])
        with self.assertRaises(ValueError):aligned(d,x.iloc[:1])
    def test_convex(self):
        w=learn_weights(np.eye(3),np.array([.5,.2,.3]),.25)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue((w>=0).all())
def main():
    out=Path("reports/combined_feature_tournament");out.mkdir(parents=True,exist_ok=True)
    root=Path("reports")
    bp=root/"feature_family_ablation";pp=root/"play_feature_ablation"
    d=pd.read_parquet(root/"long_game_benchmark/panel.parquet")
    base=safe_weekly_features(d,6)
    box=aligned(d,pd.read_parquet(bp/"feature_values.parquet"))
    play=aligned(d,pd.read_parquet(pp/"feature_values.parquet"))
    extra=box.merge(play,on="game_id",validate="one_to_one")
    if any(c.endswith(("_x","_y")) for c in extra):raise ValueError("Conflicting feature names")
    new,t=points(d,base,extra)
    archive_box=archived_points(bp/"point_forecasts.parquet",{"compact":"compact","plus_yards":"box_yards","plus_first_downs":"box_first_downs","plus_efficiency":"box_efficiency"})
    archive_play=archived_points(pp/"point_forecasts.parquet",{"raw_epa":"play_raw_epa","raw_situational":"play_raw_situational","raw_success":"play_raw_success","adj_explosives":"play_adj_explosives"})
    archive=pd.concat([archive_box,archive_play],ignore_index=True)
    truth=d[KEY+Y].set_index("game_id")
    for name,g in archive.groupby("model"):
        ref=truth.loc[g.game_id].reset_index()
        pd.testing.assert_frame_equal(g[KEY+Y].reset_index(drop=True),ref[KEY+Y],check_dtype=False)
    all_points=pd.concat([archive,new],ignore_index=True)
    x=grade(all_points)
    # Selector may pick a fixed distribution variant; pool stays separate.
    selected=select_prior(x);pooled,w=pool(archive,POOL_NAMES)
    x=pd.concat([x,selected,pooled],ignore_index=True)
    if x.duplicated(["game_id","model"]).any():raise ValueError("Duplicate grades")
    r=matched_summary(x,"compact")
    x.to_parquet(out/"distribution_scores.parquet",index=False);all_points.to_parquet(out/"point_forecasts.parquet",index=False)
    t.to_csv(out/"fit_runtime.csv",index=False);w.to_csv(out/"pool_weights.csv",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    choice=selected[["season","selected_model"]].drop_duplicates().to_dict("records")
    result=dict(results=r,choices=choice,pool_weights=w.to_dict("records"),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [bp/"feature_values.parquet",pp/"feature_values.parquet",bp/"point_forecasts.parquet",pp/"point_forecasts.parquet"]},
        limitations=["Candidate groups motivated by earlier exploratory results; all periods including 2026 previously examined.",
        "Identical archived feature values, annual ridge fits, paired residual distributions. No new vintage claims. Box features have per-game cutoff; play features use weekly cutoff.",
        "Pool weights prior three OOS seasons only, shrunk halfway to equal. Not a proof of fresh performance. Learned pool may have shorter warmup; check matched cohort n.",
        "No final-score/OT, no actual pregame personnel or weather, no production changes."])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("COMBINED_RESULTS",json.dumps(r),flush=True);print("COMBINED_CHOICES",json.dumps(choice),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
