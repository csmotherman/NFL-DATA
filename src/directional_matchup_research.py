"""Directional matchup distribution research on ordinary regulation scrimmage plays.

The observed family is a conditional input, not a known play call. Target depth,
direction, sack, scramble and unknown are mutually exclusive realized categories.
No realized subtype enters the marginal EPA or subtype probability forecast.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.linear_model import LogisticRegression,Ridge
from tactical_matchup_research import estimator,KEY
from play_matchup_research import prepare,COLS,STATE
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

CATEGORIES={
    "dropback":[f"target_{depth}_{direction}" for depth in ("behind","short","intermediate","deep") for direction in ("left","middle","right")]+["sack","scramble","unknown"],
    "designed_run":["run_left","run_middle","run_right","unknown"]}
def aggregate(p,categories):
    x=p[KEY+["subtype","epa"]].copy()
    if not x.subtype.isin(categories).all():raise ValueError("Unexpected subtype")
    for i,c in enumerate(categories):
        mask=x.subtype.eq(c)
        x[f"n{i}"]=mask.astype(int)
        x[f"e{i}"]=x.epa.where(mask,0).fillna(0)
        x[f"k{i}"]=(mask&x.epa.notna()).astype(int)
    x["n_total"]=1
    cols=["n_total"]+[f"{prefix}{i}" for prefix in ("n","e","k") for i in range(len(categories))]
    return x.groupby(KEY,observed=True)[cols].sum().reset_index()

def unit_profiles(hist,side,categories):
    k=len(categories)
    recent=hist.sort_values(["gameday","game_id"]).groupby(side,sort=False).tail(8)
    cols=["n_total"]+[f"{prefix}{i}" for prefix in ("n","e","k") for i in range(k)]
    total=hist[cols].sum()
    freq=np.array([total[f"n{i}"] for i in range(k)],float)+1
    freq/=freq.sum()
    avg=np.array([total[f"e{i}"]/max(1,total[f"k{i}"]) for i in range(k)])
    z=recent.groupby(side,observed=True)[cols].sum()
    out=pd.DataFrame(index=z.index)
    for i in range(k):
        # Dirichlet smoothing for choice; shrink per-category execution toward
        # the league category mean, not the overall mean.
        out[f"share{i}"]=(z[f"n{i}"]+50*freq[i])/(z.n_total+50)
        out[f"edge{i}"]=(z[f"e{i}"]-avg[i]*z[f"k{i}"])/(z[f"k{i}"]+50)
    return out.reset_index()

def attach(p,categories):
    g=aggregate(p,categories);rows=[];k=len(categories)
    for (year,week),test in g.groupby(["season","week"]):
        hist=g.loc[g.gameday.lt(test.gameday.min())&g.season.ge(year-1)&((g.season<year)|(g.season.eq(year)&g.week.lt(week)))]
        if hist.empty:continue
        z=test[KEY].copy()
        for side,prefix in (("team","off_"),("opponent_team","def_")):
            a=unit_profiles(hist,side,categories)
            a=a.rename(columns={c:prefix+c for c in a if c!=side})
            z=z.merge(a,on=side,how="left",validate="many_to_one")
        rows.append(z)
    out=p.merge(pd.concat(rows,ignore_index=True),on=KEY,validate="many_to_one")
    for i in range(k):
        out[f"compat{i}"]=out[f"off_share{i}"]*out[f"def_edge{i}"]
    return out

def aligned_probs(model,frame,categories):
    q=model.predict_proba(frame)
    # Some rare categories may be absent in training. Tiny prior preserves mass.
    out=np.full((len(frame),len(categories)),1e-6)
    for j,c in enumerate(model.classes_):out[:,categories.index(c)]=q[:,j]
    return out/out.sum(axis=1,keepdims=True)

def evaluate(p,categories):
    rows=[];k=len(categories)
    share=[f"{side}_share{i}" for side in ("off","def") for i in range(k)]
    edge=[f"{side}_edge{i}" for side in ("off","def") for i in range(k)]
    variants={"state":[],"state_tendencies":share,"state_matchup":share+edge+[f"compat{i}" for i in range(k)]}
    for year in sorted(p.season.unique()):
        if year<2023:continue
        tr=p.loc[p.season.lt(year)&p.epa.notna()].copy()
        te=p.loc[p.season.eq(year)&p.epa.notna()].copy()
        if len(tr)<1000 or len(te)<500:continue
        y=pd.Categorical(te.subtype,categories=categories).codes
        truth=te.epa.to_numpy(float)
        for name,num in variants.items():
            cols=STATE+num
            choice=estimator(STATE,num,True).fit(tr[cols],tr.subtype)
            prob=aligned_probs(choice,te[cols],categories)
            direct=estimator(STATE,num,False).fit(tr[cols],tr.epa).predict(te[cols])
            conditional=[]
            for c in categories:
                sub=tr.loc[tr.subtype.eq(c)]
                if len(sub)<100:
                    conditional.append(np.full(len(te),float(sub.epa.mean()) if len(sub) else float(tr.epa.mean())))
                else:
                    conditional.append(estimator(STATE,num,False).fit(sub[cols],sub.epa).predict(te[cols]))
            mixed=(prob*np.stack(conditional,axis=1)).sum(axis=1)
            z=te[["game_id","team","season","family"]].copy()
            z["variant"]=name
            z["choice_loss"]=-np.log(prob[np.arange(len(te)),y])
            z["direct_epa"]=direct;z["integrated_epa"]=mixed;z["actual_epa"]=truth
            z["choice_brier"]=np.square(prob-np.eye(k)[y]).sum(axis=1)
            rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(loss):
    rng=np.random.default_rng(42);rows=[]
    for (year,family),g in loss.groupby(["season","family"]):
        base=g.loc[g.variant.eq("state")].groupby("game_id").choice_loss.agg(["sum","count"])
        for name,z in g.groupby("variant"):
            a=z.groupby("game_id").choice_loss.agg(["sum","count"]).join(base,rsuffix="_base",how="inner")
            if len(a)!=len(base) or not a["count"].eq(a.count_base).all():raise ValueError("Unmatched games")
            d=(a["sum"]-a.sum_base).to_numpy();n=a["count"].to_numpy()
            ix=rng.integers(0,len(n),size=(500,len(n)));boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
            # Aggregate over observed family opportunities: conditional diagnostic,
            # not a pregame volume or EPA forecast.
            tg=z.groupby(["game_id","team"])[["actual_epa","direct_epa","integrated_epa"]].mean()
            row={"season":int(year),"family":family,"variant":name,"plays":len(z),"games":len(a),"team_games":len(tg),
                 "subtype_log_loss":float(z.choice_loss.mean()),"subtype_brier":float(z.choice_brier.mean()),
                 "choice_delta":float(d.sum()/n.sum()),"game_bootstrap_95":[float(v) for v in np.quantile(boot,[.025,.975])]}
            for col in ("direct_epa","integrated_epa"):
                row[col+"_play_mse"]=float(np.square(z[col]-z.actual_epa).mean())
                row[col+"_team_game_mae"]=float(np.abs(tg[col]-tg.actual_epa).mean())
            rows.append(row)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/directional_matchup");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=prepare(nfl.load_pbp([year]).select(COLS).to_pandas(),s)
        frames.append(p)
    p=pd.concat(frames,ignore_index=True);loss=[]
    for family,cats in CATEGORIES.items():
        x=attach(p.loc[p.family.eq(family)].copy(),cats)
        loss.append(evaluate(x,cats))
    loss=pd.concat(loss,ignore_index=True);r=summarize(loss)
    loss.to_parquet(out/"paired_predictions.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"categories":CATEGORIES,"limitations":["Conditional on observed family and actual pre-snap state; not pregame forecasts.","Realized targets, sacks and scrambles are outcome categories, not intended calls.","Unknown categories preserved, no assumed target on sacks.","Prior eight games with earlier date and week; fixed smoothing, descriptive historical ability not opponent-adjusted or causal.","Team-game EPA means use observed family opportunities and are conditional diagnostics.","Retrospective exploratory folds and game-cluster intervals, no untouched forward confirmation. No simulator."]},indent=2)+"\n")
    print("DIRECTIONAL_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
