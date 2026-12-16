"""FTN matchup compatibility: predict tactical exposure and execution separately.

Blitz on dropbacks and heavy box on designed runs are realized charting
observations. Forecast exposure from prior data and known state, then integrate
conditional execution over predicted exposure. Never use actual test exposure
for the marginal EPA forecast. No simulator or production promotion.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from play_matchup_research import prepare,COLS,STATE
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","team","opponent_team","season","week","gameday"]
NUM=["unit_rate","unit_epa","unit_split_diff"]
def join_ftn(raw,chart):
    f=chart.rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"}).copy()
    keys=["game_id","play_id"]
    raw=raw.copy()
    for k in keys:
        raw[k]=raw[k].astype("string").str.replace(r"\.0$","",regex=True)
        f[k]=f[k].astype("string").str.replace(r"\.0$","",regex=True)
    f=f.loc[f[keys].notna().all(axis=1)&~f.duplicated(keys,keep=False),keys+["n_blitzers","n_defense_box"]]
    return raw.merge(f,on=keys,how="left",validate="one_to_one")

def facts(p):
    x=p.copy()
    x["n"]=1.
    x["epa0"]=x.epa.where(x.exposure.eq(0))
    x["epa1"]=x.epa.where(x.exposure.eq(1))
    return x.groupby(KEY,observed=True).agg(n=("n","sum"),events=("exposure","sum"),epa_sum=("epa","sum"),epa_n=("epa","count"),
      epa0_sum=("epa0","sum"),epa0_n=("epa0","count"),epa1_sum=("epa1","sum"),epa1_n=("epa1","count")).reset_index()

def profiles(history,side):
    # Latest eight completed games with valid charting for the chosen family.
    h=history.sort_values(["gameday","game_id"]).groupby(side,sort=False).tail(8)
    z=h.groupby(side)[["n","events","epa_sum","epa_n","epa0_sum","epa0_n","epa1_sum","epa1_n"]].sum()
    rate=z.events/z.n
    overall=z.epa_sum/z.epa_n.replace(0,np.nan)
    a=z.epa1_n;b=z.epa0_n
    eff=a*b/(a+b).replace(0,np.nan)
    diff=(z.epa1_sum/a.replace(0,np.nan)-z.epa0_sum/b.replace(0,np.nan))*eff/(eff+40)
    return pd.DataFrame({"unit_rate":rate.where(z.n>=30),"unit_epa":overall.where(z.epa_n>=30),
      "unit_split_diff":diff.where(a.ge(10)&b.ge(10))}).reset_index()

def attach_history(p):
    g=facts(p);frames=[]
    for (season,week),test in g.groupby(["season","week"]):
        hist=g.loc[g.gameday.lt(test.gameday.min())&g.season.ge(season-1)&((g.season<season)|(g.season.eq(season)&g.week.lt(week)))]
        if hist.empty:continue
        z=test[KEY].copy()
        for side,prefix in [("team","off_"),("opponent_team","def_")]:
            a=profiles(hist,side).rename(columns={k:prefix+k for k in NUM})
            z=z.merge(a,on=side,how="left",validate="many_to_one")
        frames.append(z)
    out=p.merge(pd.concat(frames,ignore_index=True),on=KEY,how="inner",validate="many_to_one")
    # High exposure is a matchup between a defense's usage and the offense's
    # relative execution against that exposure. Products are centered using
    # training-only scaling in the model, not the held-out sample.
    out["compat_off"]=out.off_unit_split_diff*out.def_unit_rate
    out["compat_def"]=out.def_unit_split_diff*out.off_unit_rate
    return out

def estimator(cat,num,binary):
    trans=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat),
      ("num",make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler()),num)])
    m=LogisticRegression(C=.05,max_iter=500) if binary else Ridge(alpha=200.)
    return make_pipeline(trans,m)

def fit_exposure(train,test,num):
    m=estimator(STATE,num,True).fit(train[STATE+num],train.exposure)
    return np.clip(m.predict_proba(test[STATE+num])[:,1],.001,.999)

def evaluate(p):
    rows=[];nums=[prefix+k for prefix in ("off_","def_") for k in NUM]
    # Compare on same charted plays; do not treat uncharted rows as zero exposure.
    for year in sorted(p.season.unique()):
        if year<2024:continue
        tr=p.loc[p.season.lt(year)&p.epa.notna()].copy()
        te=p.loc[p.season.eq(year)&p.epa.notna()].copy()
        if len(tr)<1000 or len(te)<500:continue
        probs={}
        variants={"state":[],"state_units":nums,"state_compatibility":nums+["compat_off","compat_def"]}
        for name,num in variants.items():
            q=fit_exposure(tr,te,num);probs[name]=q
            y=te.exposure.to_numpy(float)
            z=te[["game_id","season","family"]].copy()
            z["task"]="exposure";z["variant"]=name;z["loss"]=-(y*np.log(q)+(1-y)*np.log(1-q));rows.append(z)
            # Direct EPA baseline using no actual exposure.
            direct=estimator(STATE,num,False).fit(tr[STATE+num],tr.epa)
            pred=direct.predict(te[STATE+num])
            z=te[["game_id","season","family"]].copy();z["task"]="epa";z["variant"]="direct_"+name;z["loss"]=np.abs(pred-te.epa);rows.append(z)
            # Fit separate conditional models; at test time integrate both
            # possible exposures using forecast q, not the observed exposure.
            conditional=[]
            for v in (0,1):
                sub=tr.loc[tr.exposure.eq(v)]
                model=estimator(STATE,num,False).fit(sub[STATE+num],sub.epa)
                conditional.append(model.predict(te[STATE+num]))
            pred=(1-q)*conditional[0]+q*conditional[1]
            z=te[["game_id","season","family"]].copy();z["task"]="epa";z["variant"]="integrated_"+name;z["loss"]=np.abs(pred-te.epa);rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summary(loss):
    rng=np.random.default_rng(42);rows=[]
    for (year,family,task),g in loss.groupby(["season","family","task"]):
        base="state" if task=="exposure" else "direct_state"
        b=g.loc[g.variant.eq(base)].groupby("game_id").loss.agg(["sum","count"])
        for name,v in g.groupby("variant"):
            a=v.groupby("game_id").loss.agg(["sum","count"]).join(b,rsuffix="_base",how="inner")
            if len(a)!=len(b) or not a["count"].eq(a.count_base).all():raise ValueError("unmatched sample")
            d=(a["sum"]-a.sum_base).to_numpy();n=a["count"].to_numpy()
            ix=rng.integers(0,len(n),size=(500,len(n)));boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
            rows.append({"season":int(year),"family":family,"task":task,"variant":name,"plays":len(v),"games":len(a),"loss":float(v.loss.mean()),"delta":float(d.sum()/n.sum()),"game_bootstrap_95":[float(k) for k in np.quantile(boot,[.025,.975])]})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/tactical_matchup");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for y in range(2022,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([y]).select(COLS).to_pandas()
        p=prepare(join_ftn(raw,nfl.load_ftn_charting([y]).to_pandas()),s)
        for family,col,threshold,upper in [("dropback","n_blitzers",1,11),("designed_run","n_defense_box",8,11)]:
            q=p.loc[p.family.eq(family)].copy()
            val=pd.to_numeric(q[col],errors="coerce");valid=val.between(0,upper)
            if family=="designed_run":valid&=val.gt(0)
            q["exposure"]=val.ge(threshold).astype(float).where(valid)
            print("TACTICAL_COVERAGE",json.dumps({"season":y,"family":family,"eligible":len(q),"charted":int(valid.sum()),"exposed":int(q.exposure.sum())}),flush=True)
            frames.append(q.loc[valid].copy())
    p=pd.concat(frames,ignore_index=True);loss=[]
    for family,g in p.groupby("family"):
        x=attach_history(g)
        loss.append(evaluate(x))
    loss=pd.concat(loss,ignore_index=True);r=summary(loss)
    loss.to_parquet(out/"paired_losses.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Only charted eligible plays, not all NFL plays.","Observed family is a conditional input, not known before play choice.","Blitz means at least one FTN blitzer; heavy box means at least eight defenders; neither is assumed causal.","Historical corrected data and eight prior charted games; no pregame starter, injuries or strength adjustment.","Fixed model penalties and interaction terms, exploratory annual folds, not fresh confirmation.","Game-cluster intervals do not capture serial dependence or model selection. No simulator."]},indent=2)+"\n")
    print("TACTICAL_MATCHUP_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
