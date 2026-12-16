"""Matchup analog residual research on archived out-of-sample forecasts.

Compare generic team residuals with similarity-weighted historical matchups.
Every residual donor predates the forecast week and date. No target-game
outcomes or realized current-game state in similarity features.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from regulation_prototype import prior

KEY=["game_id","team"]
METRICS=["epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","sack_rate","snaps","drives","neutral_clock"]
STYLE=["dropback_rate","is_motion_rate","no_huddle_rate","shotgun_rate"]
OFF=["off_"+k for k in METRICS+STYLE if k not in METRICS or k not in STYLE]+["off_dropback_rate"]
OFF=list(dict.fromkeys(OFF))
DEF=["def_"+k for k in METRICS+STYLE if k not in METRICS or k not in STYLE]+["def_dropback_rate"]
DEF=list(dict.fromkeys(DEF))
PACE=["opp_"+k for k in ("snaps","drives","neutral_clock","dropback_rate")]

def features(ctx):
    needed=list(dict.fromkeys(METRICS+STYLE))
    a=ctx[KEY+["season","week","gameday","opponent_team"]+[k+"_8" for k in needed]+["opp_def_"+k+"_8" for k in needed]].copy()
    a=a.rename(columns={**{k+"_8":"off_"+k for k in needed},**{"opp_def_"+k+"_8":"def_"+k for k in needed}})
    b=ctx[KEY+[k+"_8" for k in ("snaps","drives","neutral_clock","dropback_rate")]].rename(columns={"team":"opponent_team",**{k+"_8":"opp_"+k for k in ("snaps","drives","neutral_clock","dropback_rate")}})
    a=a.merge(b,on=["game_id","opponent_team"],validate="one_to_one")
    a["gameday"]=pd.to_datetime(a.gameday)
    return a

def distances(h,r,cols):
    a=h[cols].to_numpy(float);b=r[cols].to_numpy(float)
    sd=np.nanstd(a,axis=0)
    valid=np.isfinite(a)&np.isfinite(b)&np.isfinite(sd)&(sd>1e-8)
    v=np.divide(a-b,sd,out=np.zeros_like(a),where=valid)
    n=valid.sum(axis=1)
    # Reject sparse comparisons, use average squared standardized distance.
    return np.divide((v*v).sum(axis=1),n,out=np.full(len(a),np.inf),where=n>=max(2,len(cols)//2))

def estimate(h,r,mask,cols=None):
    w=np.asarray(mask,float)
    if cols is not None:
        d=distances(h,r,cols)
        w*=np.exp(-.5*d)
        w[~np.isfinite(d)]=0.
    n=w.sum()
    # Shrink low effective information; weighted support is not an independent
    # sample count. Fixed 20-game prior keeps rare matches conservative.
    return float(w@h.residual.to_numpy(float)/(n+20)),float(n)

def evaluate(p):
    rows=[]
    for target,x in p.groupby("target"):
        for (year,week),te in x.loc[x.season.ge(2024)].groupby(["season","week"]):
            h=prior(x,year,week,te.gameday.min()).copy()
            if len(h)<100:continue
            h["residual"]=h.actual-h.pred
            for _,r in te.iterrows():
                own=h.team.eq(r.team);opp=h.opponent_team.eq(r.opponent_team)
                o,no=estimate(h,r,own);d,nd=estimate(h,r,opp)
                so,nso=estimate(h,r,own,DEF+PACE);sd,nsd=estimate(h,r,opp,OFF)
                g,ng=estimate(h,r,np.ones(len(h)),OFF+DEF+PACE)
                variants={"additive":(0.,0.),"team_residual":(.5*(o+d),no+nd),"same_team_analogs":(.5*(so+sd),nso+nsd),
                          "league_analogs":(g,ng),"combined_analogs":(.5*g+.25*(so+sd),ng+nso+nsd)}
                for name,(adj,support) in variants.items():
                    rows.append(dict(season=int(year),week=int(week),game_id=r.game_id,team=r.team,target=target,variant=name,actual=float(r.actual),base=float(r.pred),pred=float(r.pred+adj),adjustment=adj,weighted_support=support))
    return pd.DataFrame(rows)

def summarize(x):
    rows=[];rng=np.random.default_rng(42)
    x=x.assign(loss=lambda z:abs(z.pred-z.actual),baseline_loss=lambda z:abs(z.base-z.actual))
    for (year,target,name),g in x.groupby(["season","target","variant"]):
        # The high-adjustment group uses no observed outcomes for membership.
        # It is a retrospective quantile stratum, not a live selection threshold.
        q=g.adjustment.abs().quantile(.8)
        for label,v in (("all",g),("largest_adjustments",g.loc[g.adjustment.abs().ge(q)])):
            d=v.assign(delta=v.loss-v.baseline_loss).groupby("game_id").delta.agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),target=target,variant=name,group=label,team_games=len(v),
                mae=float(v.loss.mean()),baseline_mae=float(v.baseline_loss.mean()),mean_abs_adjustment=float(v.adjustment.abs().mean()),
                mean_support=float(v.weighted_support.mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",default="reports/matchup_analogs");a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ctx=features(pd.read_parquet("reports/football_context/context_panel.parquet"))
    p=pd.read_parquet("reports/matchup_needle/predictions.parquet")
    p=p.loc[p.variant.eq("additive_core")].drop(columns=["season","week","opponent_team","variant"])
    x=p.merge(ctx,on=KEY,validate="many_to_one")
    if len(x)!=len(p):raise ValueError("Missing analog feature rows")
    z=evaluate(x);r=summarize(z);z.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Similarity uses prior eight-game team metrics, not confirmed personnel, film coverage or causal tactical identity. Donors are earlier out-of-sample additive-core residuals, never realized target-game features.","Fixed distance and shrinkage choices; 2024–26 repeated retrospective validation, not untouched. No multiplicity or serial-dependence correction. Largest-adjustment groups are retrospective feature-only quantiles, not predeclared live thresholds.","Historical source corrections not archived. No production promotion."]},indent=2)+"\n")
    print("ANALOG_RESULTS",json.dumps([v for v in r if v["season"]==2026]),flush=True)
if __name__=="__main__":main()
