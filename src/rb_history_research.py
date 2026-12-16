"""Stability and recency test for portable rushing ratings.
Compare single-season and two-season features at the SAME week-13 cutoff
across historical seasons. Prior-year metrics are carried with opportunity-
weighted shrinkage, never future performance. Forecast next-year week-13
NGS RYOE, conditional on qualifying volume. Separate from final talent claims.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from rb_composite_research import season_profile
from rb_context_contact import contact_join
from rb_talent_research import clean_team
from nfl_edge import configure_cache

FEATURES=["ypc","ryoe","after","broken","adj_yards","adj_epa","adj_success","adj_explosive","adj_stuff_avoided"]
SOURCE={k:"n" for k in FEATURES}
SOURCE.update(ryoe="ngs_n",after="contact_n",broken="contact_n")
MODELS={
    "raw_current":["ypc"],
    "tracking_current":["ryoe"],
    "contact_current":["ryoe","after","broken"],
    "full_current":FEATURES,
    "tracking_history":["history_ryoe"],
    "contact_history":["history_ryoe","history_after","history_broken"],
    "full_history":["history_"+k for k in FEATURES],
    "full_current_history":FEATURES+["history_"+k for k in FEATURES],
}
def blend(current,previous,n_current,n_previous,decay):
    if not np.isfinite(decay) or not 0<=decay<=1:raise ValueError("Invalid history decay")
    a=np.asarray(current,float);b=np.asarray(previous,float)
    n=np.asarray(n_current,float);m=np.asarray(n_previous,float)
    valid=np.isfinite(b)&np.isfinite(m)&(m>0)
    w=np.where(valid,decay*m,0.)
    # Current must be observed; previous history can be absent for rookies.
    return np.divide(n*a+w*np.where(valid,b,0.),n+w,out=np.full(a.shape,np.nan),where=(n+w)>0)

def feature_year(now,old,year):
    cols=["player_id"]+FEATURES+["n","ngs_n","contact_n"]
    a=now.copy()
    if old is not None:
        a=a.merge(old[cols],on="player_id",how="left",suffixes=("","_prev"),validate="one_to_one")
    else:
        for k in cols[1:]:a[k+"_prev"]=np.nan
    for k in FEATURES:
        den=SOURCE[k]
        a["history_"+k]=blend(a[k],a[k+"_prev"],a[den],a[den+"_prev"],.5)
    a["prior_available"]=a.n_prev.ge(80)&a.ngs_n_prev.ge(60)&a.contact_n_prev.ge(60)
    a["year"]=year
    return a

def eligible(a):
    cols=FEATURES+["history_"+k for k in FEATURES]
    return a.n.ge(80)&a.ngs_n.ge(60)&a.contact_n.ge(60)&np.isfinite(a[cols].to_numpy(float)).all(axis=1)

def pairs(current,full):
    rows=[];profiles={}
    for year in sorted(current):
        a=feature_year(current[year],full.get(year-1),year)
        profiles[year]=a
        if year+1 not in current:continue
        b=current[year+1][["player_id","team","team_n","n","ngs_n","ryoe","ypc"]].rename(columns={k:k+"_next" for k in ("team","team_n","n","ngs_n","ryoe","ypc")})
        z=a.merge(b,on="player_id",validate="one_to_one")
        z=z.loc[eligible(z)&z.n_next.ge(80)&z.ngs_n_next.ge(60)&np.isfinite(z.ryoe_next)&np.isfinite(z.ypc_next)].copy()
        z["target_year"]=year+1
        z["mover"]=z.team.ne(z.team_next)&z.team_n.eq(1)&z.team_n_next.eq(1)
        rows.append(z)
    return pd.concat(rows,ignore_index=True),profiles

def model_fit(a,cols,target,year):
    if len(a)<40 or not a.target_year.le(year).all():raise ValueError("Invalid chronological cutoff")
    m=make_pipeline(StandardScaler(),Ridge(alpha=20.))
    return m.fit(a[cols],a[target])

def evaluate(z):
    out=[]
    for year in sorted(z.year.unique()):
        tr=z.loc[z.target_year.le(year)];te=z.loc[z.year.eq(year)]
        if len(tr)<40 or len(te)<10:continue
        for target in ("ryoe_next","ypc_next"):
            for name,cols in MODELS.items():
                model=model_fit(tr,cols,target,year)
                d=te[["player_id","year","target_year","mover","prior_available"]].copy()
                d["target"]=target;d["variant"]=name;d["actual"]=te[target];d["pred"]=model.predict(te[cols]);out.append(d)
    return pd.concat(out,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for target,g in x.groupby("target"):
        for cohort,h in (("all",g),("movers",g.loc[g.mover]),("has_history",g.loc[g.prior_available])):
            for window,v in (("all",h),("2025_26",h.loc[h.target_year.ge(2025)])):
                if len(v)==0:continue
                p=v.pivot(index=["player_id","year"],columns="variant",values="pred")
                y=v.loc[v.variant.eq("raw_current")].set_index(["player_id","year"]).actual.reindex(p.index)
                if p.isna().any().any():raise ValueError("Mismatched predictions")
                for name in p:
                    baseline=name.replace("_history","_current") if name in ("tracking_history","contact_history","full_history") else "full_current" if name=="full_current_history" else "raw_current"
                    err=abs(p[name]-y);base=abs(p[baseline]-y)
                    d=(err-base).groupby(level="player_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)));boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    ranks=pd.DataFrame({"p":p[name],"y":y}).groupby(level="year").rank(pct=True)
                    rho=spearmanr(ranks.p,ranks.y).statistic if len(y)>=10 else np.nan
                    rows.append(dict(target=target,cohort=cohort,window=window,variant=name,n=len(y),players=len(d),mae=float(err.mean()),baseline=baseline,baseline_mae=float(base.mean()),delta95=np.quantile(boot,[.025,.975]).tolist(),rho=float(rho) if np.isfinite(rho) else None))
    return rows

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/rb_history");out.mkdir(parents=True,exist_ok=True)
    p=pd.read_parquet("reports/rb_talent/plays.parquet");n=pd.read_parquet("reports/rb_talent/ngs_matched.parquet")
    names=pd.read_csv("reports/rb_talent/rankings.csv").set_index("player_id").name.to_dict()
    players=nfl.load_players().to_pandas();full={};current={}
    for y in range(2018,2027):
        x=p.loc[p.season.eq(y)];ng=n.loc[n.season.eq(y)]
        box=nfl.load_player_stats([y],summary_level="week").to_pandas()
        box=box.loc[box.game_id.isin(x.game_id)].copy();box["team"]=clean_team(box.team)
        c,a=contact_join(nfl.load_pfr_advstats([y],stat_type="rush",summary_level="week").to_pandas(),players,box)
        full[y]=season_profile(x,ng,c)
        current[y]=season_profile(x.loc[x.week.le(13)],ng.loc[ng.week.le(13)],c.loc[c.week.le(13)])
        print("RB_HISTORY_SOURCE",json.dumps(dict(season=y,carries=len(x),week13_carries=int(x.week.le(13).sum()),**a)),flush=True)
    z,profiles=pairs(current,full);pred=evaluate(z);r=summarize(pred)
    a=profiles[2026].copy();a["eligible"]=eligible(a)&a.n.ge(100);a["name"]=a.player_id.map(names)
    tr=z.loc[z.target_year.le(2025)]
    for name,cols in MODELS.items():
        m=model_fit(tr,cols,"ryoe_next",2025)
        a[name]=np.nan
        a.loc[a.eligible,name]=m.predict(a.loc[a.eligible,cols])
        a[name+"_rank"]=a[name].rank(ascending=False,method="min")
    a=a.sort_values("contact_history_rank")
    a.to_csv(out/"rankings.csv",index=False);z.to_parquet(out/"pairs.parquet",index=False);pred.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Week 13 snapshots for both feature and future target years; earlier complete seasons provide history. This is retrospective next-year RYOE prediction conditional on future minimum carries, not true talent or current full-season ranking. NGS qualifying weeks and exact PFR matches select higher-workload runners.","Fixed prior-year weight .5 per carry. Blended adjusted effects are already regularized, not a joint multiyear fit. Missing prior history falls back to current stats; no missing current inputs imputed. Current 2026 rankings use data through week 13 only and training outcome years <=2025; model variants shown rather than selected using held-out results.","Player-cluster bootstrap does not account for team or season dependence; mover sample small. No age/health adjustment, direct OL grades, receiving or pass protection; no production promotion."]},indent=2)+"\n")
    print("RB_HISTORY_RESULTS",json.dumps([v for v in r if v["window"]=="all" and v["target"]=="ryoe_next"]),flush=True)
    print("RB_HISTORY_RANK",a.loc[a.eligible,["name","team","n","ryoe","after","broken","contact_current","contact_history","full_history","contact_history_rank"]].head(20).to_json(orient="records"),flush=True)
if __name__=="__main__":main()
