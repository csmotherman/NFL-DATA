"""Chronological RB rating benchmark with independently observed tracking labels.

Primary target: next-season qualifying NGS rushing yards over expectation
per carry. This is a proxy for portable rushing production, not latent talent.
Same complete-case cohort across model variants; explicit coverage and mover
sensitivity. Do not fit on 2026 outcomes for the provisional current rating.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
from rb_talent_research import ratings,ngs_rates,clean_team
from rb_context_contact import contact_join,contact_rates
from nfl_edge import configure_cache

BASE=["ypc"]
ADJ=["adj_yards"]
TRACK=["ryoe"]
PBP=["ypc","adj_yards","adj_epa","adj_success","adj_explosive","adj_stuff_avoided"]
FULL=PBP+["ryoe","after","broken"]
MODELS={"raw":BASE,"adjusted":ADJ,"tracking":TRACK,"pbp_composite":PBP,"tracking_contact":["ryoe","after","broken"],"all_sources":FULL}
MIN_CARRIES=80
MIN_SOURCE=60
PENALTY=20.

def season_profile(x,n,c):
    g=ratings(x,"yards").rename(columns={"raw":"ypc","adjusted":"adj_yards"})
    g=g[["n","ypc","adj_yards"]]
    for m in ("epa","success","explosive","stuff_avoided"):
        g["adj_"+m]=ratings(x,m).adjusted
    g=g.join(ngs_rates(n)).join(contact_rates(c))
    g["team"]=x.groupby("player_id").team.agg(lambda z:z.value_counts().index[0])
    g["team_n"]=x.groupby("player_id").team.nunique()
    return g.reset_index()

def make_pairs(profiles):
    out=[]
    for y in sorted(profiles):
        if y+1 not in profiles:continue
        a=profiles[y];b=profiles[y+1]
        z=a.merge(b,on="player_id",suffixes=("_old","_new"),validate="one_to_one")
        z["year"]=y;z["target_year"]=y+1
        z["mover"]=z.team_old.ne(z.team_new)&z.team_n_old.eq(1)&z.team_n_new.eq(1)
        z=z.loc[z.n_old.ge(MIN_CARRIES)&z.n_new.ge(MIN_CARRIES)]
        out.append(z)
    return pd.concat(out,ignore_index=True)

def cohort(pairs,target):
    # Compare all feature sets on exactly the same sample; no imputed contact
    # or tracking statistics. Future volume qualification is evaluation only.
    z=pairs.loc[pairs.ngs_n_old.ge(MIN_SOURCE)&pairs.contact_n_old.ge(MIN_SOURCE)].copy()
    if target=="ryoe_new":z=z.loc[z.ngs_n_new.ge(MIN_CARRIES)]
    cols=[k+"_old" for k in FULL]+[target]
    z=z.loc[np.isfinite(z[cols].to_numpy(float)).all(axis=1)].copy()
    return z

def fit_model(train,cols,target,cutoff):
    if len(train)<40 or not train.target_year.le(cutoff).all():raise ValueError("Invalid training cutoff")
    model=make_pipeline(StandardScaler(),Ridge(alpha=PENALTY))
    model.fit(train[[k+"_old" for k in cols]].to_numpy(float),train[target].to_numpy(float))
    return model

def evaluate(pairs):
    out=[];coef=[];coverage=[]
    for target in ("ryoe_new","ypc_new"):
        x=cohort(pairs,target)
        for year in sorted(pairs.year.unique()):
            test=x.loc[x.year.eq(year)];train=x.loc[x.target_year.le(year)]
            coverage.append(dict(target=target,year=int(year),eligible_pairs=int(pairs.year.eq(year).sum()),matched_pairs=len(test),training_pairs=len(train),movers=int(test.mover.sum())))
            if len(train)<40 or len(test)<10:continue
            for name,cols in MODELS.items():
                model=fit_model(train,cols,target,int(year))
                pred=model.predict(test[[k+"_old" for k in cols]].to_numpy(float))
                d=test[["player_id","year","target_year","mover","team_old","team_new"]].copy()
                d["target"]=target;d["variant"]=name;d["actual"]=test[target];d["pred"]=pred;out.append(d)
                for col,v in zip(cols,model.named_steps["ridge"].coef_):
                    coef.append(dict(year=int(year),target=target,variant=name,feature=col,standardized_coefficient=float(v)))
    return pd.concat(out,ignore_index=True),pd.DataFrame(coef),coverage

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for target,g in x.groupby("target"):
        for window,h in (("all_oos",g),("2025_2026",g.loc[g.target_year.ge(2025)])):
            for cohort_name,v in (("all",h),("movers",h.loc[h.mover])):
                if len(v)==0:continue
                p=v.pivot(index=["player_id","year"],columns="variant",values="pred")
                y=v.loc[v.variant.eq("raw")].set_index(["player_id","year"]).actual.reindex(p.index)
                if p.isna().any().any():raise ValueError("Unmatched validation sample")
                for name in p:
                    error=abs(p[name]-y);raw=abs(p.raw-y)
                    d=(error-raw).groupby(level="player_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)))
                    boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    ranks=pd.DataFrame({"p":p[name],"y":y}).groupby(level="year").rank(pct=True)
                    rho=spearmanr(ranks.p,ranks.y).statistic if len(ranks)>=10 else np.nan
                    rows.append(dict(target=target,window=window,cohort=cohort_name,variant=name,n=len(y),players=len(d),mae=float(error.mean()),raw_mae=float(raw.mean()),rho=float(rho) if np.isfinite(rho) else None,delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def provisional_current(profiles,pairs,names):
    # Frozen specification: all-source RYOE model; no selecting the winner
    # using the 2026 test results. Learn from complete outcome years <=2025.
    train=cohort(pairs,"ryoe_new");train=train.loc[train.target_year.le(2025)]
    a=profiles[2026].copy()
    a["eligible"]=a.n.ge(100)&a.ngs_n.ge(MIN_SOURCE)&a.contact_n.ge(MIN_SOURCE)&np.isfinite(a[FULL].to_numpy(float)).all(axis=1)
    a["expected_future_ryoe"]=np.nan
    model=fit_model(train,FULL,"ryoe_new",2025)
    if a.eligible.any():a.loc[a.eligible,"expected_future_ryoe"]=model.predict(a.loc[a.eligible,FULL].to_numpy(float))
    a["rank"]=a.expected_future_ryoe.rank(ascending=False,method="min")
    a["name"]=a.player_id.map(names)
    weights=dict(zip(FULL,map(float,model.named_steps["ridge"].coef_)))
    return a.sort_values("rank"),weights,len(train)

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/rb_composite");out.mkdir(parents=True,exist_ok=True)
    p=pd.read_parquet("reports/rb_talent/plays.parquet")
    n=pd.read_parquet("reports/rb_talent/ngs_matched.parquet")
    base=pd.read_csv("reports/rb_talent/rankings.csv")
    names=base.set_index("player_id").name.to_dict()
    players=nfl.load_players().to_pandas()
    profiles={};coverage=[]
    for y in range(2018,2027):
        x=p.loc[p.season.eq(y)]
        box=nfl.load_player_stats([y],summary_level="week").to_pandas()
        box=box.loc[box.game_id.isin(x.game_id)].copy();box["team"]=clean_team(box.team)
        c,a=contact_join(nfl.load_pfr_advstats([y],stat_type="rush",summary_level="week").to_pandas(),players,box)
        profiles[y]=season_profile(x,n.loc[n.season.eq(y)],c)
        coverage.append(dict(season=y,**a));print("RB_COMPOSITE_SOURCE",json.dumps(coverage[-1]),flush=True)
    pairs=make_pairs(profiles)
    x,coef,support=evaluate(pairs)
    r=summarize(x)
    cur,w,ntrain=provisional_current(profiles,pairs,names)
    x.to_parquet(out/"predictions.parquet",index=False);pairs.to_parquet(out/"pairs.parquet",index=False)
    coef.to_csv(out/"coefficients.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);cur.to_csv(out/"provisional_rankings.csv",index=False)
    (out/"report.json").write_text(json.dumps({"coverage":coverage,"sample_support":support,"results":r,"current_weights":w,"current_training_pairs":ntrain,"limitations":["Forecast target is next-season observed RYOE, not true individual ability; independent tracking model still affected by role and blocking. Secondary target raw YPC includes team environment. All-source complete-case selection favors high-volume runners and excludes missing PFR or NGS. Minimum 80 PBP carries in both years for retrospective evaluation, 60 old source carries and 80 future NGS carries for tracking target. Cannot forecast who qualifies next year.","Annual feature fits use completed season observations; 2026 partial-season feature distribution differs from full seasons. Expanding annual training includes labels no later than feature season; current rating frozen using outcome years <=2025. Fixed alpha, no post-test winner selection. Rank pooling within years; player-cluster bootstrap ignores common team and season effects. Small mover sample, no causal OL isolation. FTN separate matched experiment, not in this long-history model. Provisional ranking only, no production promotion."]},indent=2)+"\n")
    print("RB_COMPOSITE_SUPPORT",json.dumps(support),flush=True)
    print("RB_COMPOSITE_RESULTS",json.dumps(r),flush=True)
    print("RB_COMPOSITE_WEIGHTS",json.dumps({"weights":w,"training_pairs":ntrain}),flush=True)
    print("RB_COMPOSITE_RANK",cur.loc[cur.eligible,["rank","name","team","n","ypc","ryoe","after","broken","expected_future_ryoe"]].head(25).to_json(orient="records"),flush=True)
if __name__=="__main__":main()
