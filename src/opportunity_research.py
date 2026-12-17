"""Pregame team opportunity forecasting from archived OOS script means.

No simulation reruns. Forecast the four primitive counts, reconstruct total
scrimmage snaps, and compare against original Phase 19 rolling controls.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

VOLUME=["blocks","dropbacks","rushes","huddles","snaps"]
Y=VOLUME[:4]
MODELS=["league_volume","team_last8","matchup_last8","drive_team_raw","drive_team_mean","drive_team_cdf","snap_league_raw","snap_league_mean","snap_league_cdf","snap_team_raw","snap_team_mean","snap_team_cdf"]
KEY=["game_id","side"]
BASE="matchup_last8"

def panel(x,s):
    if x.duplicated(["game_id","model"]).any():raise ValueError("Duplicate archived forecasts")
    if set(x.model)!=set(MODELS):raise ValueError("Missing archived model")
    if not x.groupby("game_id").model.nunique().eq(len(MODELS)).all():raise ValueError("Incomplete model panel")
    frames=[]
    for side,other in (("home","away"),("away","home")):
        a=x.loc[x.model.eq(BASE),["game_id","season","week"]+[side+"_"+k+"_actual" for k in VOLUME]].copy()
        a=a.rename(columns={side+"_"+k+"_actual":k+"_actual" for k in VOLUME})
        a["side"]=side
        for name in MODELS:
            b=x.loc[x.model.eq(name),["game_id"]+[p+"_"+k+"_pred" for p in (side,other) for k in VOLUME]]
            b=b.rename(columns={p+"_"+k+"_pred":name+"_"+("own" if p==side else "opp")+"_"+k for p in (side,other) for k in VOLUME})
            a=a.merge(b,on="game_id",validate="one_to_one")
        b=x.loc[x.model.eq("snap_team_cdf"),["game_id","anchor_home","anchor_away"]].rename(columns={"anchor_"+side:"anchor_own","anchor_"+other:"anchor_opp"})
        a=a.merge(b,on="game_id",validate="one_to_one")
        a=a.merge(s[["game_id",side+"_team",other+"_team"]].rename(columns={side+"_team":"team",other+"_team":"opponent"}),on="game_id",validate="one_to_one")
        a["home"]=int(side=="home");a["margin"]=a.anchor_own-a.anchor_opp;a["total"]=a.anchor_own+a.anchor_opp
        frames.append(a)
    z=pd.concat(frames,ignore_index=True)
    if z.duplicated(KEY).any():raise ValueError("Duplicate team/game")
    np.testing.assert_allclose(z.snaps_actual,z.dropbacks_actual+z.rushes_actual)
    if z.isna().any().any():raise ValueError("Missing pregame features")
    return z

def constrain(a):
    a=np.maximum(np.asarray(a,float),0)
    # Blocks >=0; no-huddle observations cannot exceed scrimmage plays.
    snaps=a[:,1]+a[:,2]
    a[:,3]=np.minimum(a[:,3],snaps)
    return np.column_stack([a,snaps])

def archive(z,name):
    return z[[name+"_own_"+k for k in VOLUME]].to_numpy(float)

def predict(h,q,variant):
    base=archive(q,BASE)[:,:4]
    anchors=["home","margin","total","anchor_own","anchor_opp"]
    cols=anchors+[name+"_"+side+"_"+k for name in MODELS[:3] for side in ("own","opp") for k in VOLUME]
    if variant in ("ridge_sim","ridge_sim_team","boost_sim"):
        cols += [name+"_"+side+"_"+k for name in ("drive_team_cdf","snap_team_cdf","snap_league_cdf") for side in ("own","opp") for k in VOLUME]
    target=h[[k+"_actual" for k in Y]].to_numpy(float)-archive(h,BASE)[:,:4]
    if variant=="boost_sim":
        offsets=[]
        for i in range(len(Y)):
            m=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=7,min_samples_leaf=60,l2_regularization=25.,learning_rate=.06,early_stopping=False,random_state=42)
            m.fit(h[cols],target[:,i]);offsets.append(m.predict(q[cols]))
        off=np.column_stack(offsets)
    else:
        trans=[("numeric",StandardScaler(),cols)]
        if variant in ("ridge_team","ridge_sim_team"):trans.append(("team",OneHotEncoder(handle_unknown="ignore"),["team","opponent"]))
        m=make_pipeline(ColumnTransformer(trans),Ridge(alpha=150.,solver="lsqr",tol=1e-7))
        m.fit(h,target);off=m.predict(q)
    return constrain(base+off)

def evaluate(z,s):
    rows=[]
    z=z.copy();z["refit_week"]=((z.week-1)//4)*4+1
    for (yr,wk),q in z.loc[z.season.ge(2018)].groupby(["season","refit_week"],sort=True):
        ids=set(release_history(s,yr,wk));h=z.loc[z.game_id.isin(ids)]
        if ids&set(q.game_id) or len(h)<300:raise ValueError("Invalid prior cohort")
        candidates={name:archive(q,name) for name in MODELS}
        for w in (.25,.5,.75):
            candidates["blend_"+str(w)]=constrain((1-w)*archive(q,BASE)[:,:4]+w*archive(q,"snap_team_cdf")[:,:4])
        for name in ("ridge_base","ridge_team","ridge_sim","ridge_sim_team","boost_sim"):
            candidates[name]=predict(h,q,name)
        for name,a in candidates.items():
            np.testing.assert_allclose(a[:,4],a[:,1]+a[:,2],atol=1e-8)
            r=q[KEY+["season","week","team","opponent"]+[k+"_actual" for k in VOLUME]].copy()
            r["model"]=name
            for i,k in enumerate(VOLUME):r[k+"_pred"]=a[:,i]
            rows.append(r)
        print("OPPORTUNITY_FOLD",json.dumps(dict(season=int(yr),week=int(wk),train_team_games=len(h),test_team_games=len(q))),flush=True)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rows=[]
    for window,z in (("2018_24",x.loc[x.season.between(2018,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for name,g in z.groupby("model"):
            for k in VOLUME:
                pred=k+"_pred";actual=k+"_actual"
                for base in (BASE,"team_last8","ridge_base"):
                    b=z.loc[z.model.eq(base),KEY+[pred]].rename(columns={pred:"base"})
                    j=g.merge(b,on=KEY,validate="one_to_one")
                    if len(j)!=len(g) or len(j)!=len(b):raise ValueError("Unmatched predictions")
                    e=j[pred]-j[actual];j["delta"]=e.abs()-(j.base-j[actual]).abs()
                    a=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(a),size=(1000,len(a)))
                    boot=a["sum"].to_numpy()[ix].sum(axis=1)/a["size"].to_numpy()[ix].sum(axis=1)
                    rows.append(dict(window=window,model=name,metric=k,base=base,n=len(j),mae=float(e.abs().mean()),rmse=float(np.sqrt((e**2).mean())),bias=float(e.mean()),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_conservation(self):
        x=constrain([[-1,35,25,90],[12,40,-5,-3]])
        np.testing.assert_allclose(x,[[0,35,25,60,60],[12,40,0,0,40]])
    def test_summary(self):
        rows=[]
        for name,e in ((BASE,2),("team_last8",1),("ridge_base",1)):
            r=dict(game_id="g",side="home",season=2026,week=1,model=name)
            for k in VOLUME:r[k+"_pred"]=10+e;r[k+"_actual"]=10
            rows.append(r)
        r=summarize(pd.DataFrame(rows))
        self.assertTrue(all(x["delta"]==-1 for x in r if x["model"]=="ridge_base" and x["base"]==BASE))

def main():
    root=Path("reports");out=root/"opportunity_research";out.mkdir(parents=True,exist_ok=True)
    src=root/"full_cohort_simulation/scripts.parquet";schedule=root/"feature_family_ablation/retrieved_schedule.parquet"
    x=pd.read_parquet(src);s=pd.read_parquet(schedule);s["kickoff"]=kickoff_utc(s)
    z=panel(x,s)
    if len(z)!=5182:raise ValueError("Unexpected archived cohort")
    t=time.perf_counter();pred=evaluate(z,s)
    pred.to_parquet(out/"team_opportunities.parquet",index=False)
    rows=summarize(pred);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=rows,seconds=time.perf_counter()-t,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,schedule)},limitations=[
      "2017 warmup, 2018-2026 retrospective matched games. Prior-only four-week frozen calibration uses archived OOS predictions; release times approximate. No pristine holdout.",
      "Forecast means only. Constraints preserve nonnegative volumes and exact snaps=dropbacks+rushes; no-huddle <= snaps. No calibrated joint distribution, player attribution or OT.",
      "Ridge, shallow boosting and fixed blends are candidate comparisons. Team IDs and simulation features ablated relative to rolling and anchor-only regression. No multiplicity correction. No production change. No simulation reruns."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("OPPORTUNITY_RESULTS",json.dumps(rows),flush=True)
    print("OPPORTUNITY_RUNTIME",json.dumps({"seconds":report["seconds"],"team_games":int(pred.loc[pred.model.eq(BASE)].shape[0])}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
