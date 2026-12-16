"""Matchup-specific offensive production: main effects vs football interactions.
No same-game state predictors. Retrospective annual folds; frozen earlier-fold
selection for 2026 is exploratory because the season has already been examined.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from football_research import build_panel
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","team"]
CORE=["epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","success_rate","sack_rate","qb_epa","dropback_yards","designed_rush_yards","explosive_dropback","explosive_rush","third_down_conversion","completion_rate","interception_rate"]
TACTICAL=["blitz_rate","qb_hit_rate","is_motion_rate","is_play_action_rate","is_screen_pass_rate","is_rpo_rate","shotgun_rate","no_huddle_rate","proe_pp","n_defense_box_mean"]
DEPTH=["behind_los","short_0_9","medium_10_19","deep_20plus"]
DIRECTIONS=["left","middle","right"]
def f(metric,split="all"):return metric+"__"+split
def interactions():
    d={
      "family":[(f("dropback_rate"),f("dropback_epa")),(f("dropback_rate"),f("designed_rush_epa")),(f("dropback_epa"),f("dropback_epa")),(f("designed_rush_epa"),f("designed_rush_epa"))],
      "pressure":[(f("sack_rate"),f("blitz_rate")),(f("qb_hit_rate"),f("qb_hit_rate")),(f("dropback_epa","blitz"),f("blitz_rate")),(f("dropback_epa","no_blitz"),f("blitz_rate"))],
      "depth":[(f("target_share",k),f("target_epa",k)) for k in DEPTH],
      "direction":[(f("rush_direction_share",k),f("designed_rush_epa",k)) for k in DIRECTIONS],
      "scheme":[(f(k+"_rate"),f("epa_per_play",k+"_1")) for k in ("is_motion","is_play_action","is_screen_pass","is_rpo")],
      "situational":[(f("epa_per_play",k),f("epa_per_play",k)) for k in ("neutral","red_zone","third_long","early_down")]
    }
    return {k:[("off_"+a,"def_"+b) for a,b in pairs] for k,pairs in d.items()}
PAIRS=interactions()
PACE=["snaps_8","drives_8","clock_8","neutral_clock_8"]
PAIRS["pace"]=[("own_"+k,"opp_"+k) for k in PACE]+[("own_drives_8","opp_def_drives_8"),("own_clock_8","opp_def_clock_8")]

def wide(panel,prefix):
    p=panel.loc[panel.window.eq(8),KEY+["feature","past_value","past_denominator"]].copy()
    # Sparse splits shrink toward missing rather than inventing a rate.
    p["past_value"]=p.past_value.where(p.past_denominator.ge(30))
    w=p.pivot(index=KEY,columns="feature",values="past_value")
    w.columns=[prefix+c for c in w.columns]
    return w.reset_index()

def make_table(facts,s,ctx,adjusted,reg):
    off=wide(build_panel(facts,s),"off_")
    mirror=facts.copy();mirror[["team","opponent_team"]]=mirror[["opponent_team","team"]].to_numpy()
    de=wide(build_panel(mirror,s),"def_").rename(columns={"team":"opponent_team"})
    targets=["actual_epa_per_play","actual_dropback_epa","regulation_snaps","scrimmage_drives","actual_dropback_rate"]
    c=ctx[KEY+["opponent_team","season","week"]+targets+PACE+["opp_def_"+k for k in PACE]].copy()
    c=c.rename(columns={k:"own_"+k for k in PACE})
    c=c.merge(ctx[KEY+PACE].rename(columns={"team":"opponent_team",**{k:"opp_"+k for k in PACE}}),on=["game_id","opponent_team"],validate="one_to_one")
    x=c.merge(off,on=KEY,validate="one_to_one").merge(de,on=["game_id","opponent_team"],validate="one_to_one")
    x=x.merge(reg,on=KEY,validate="one_to_one").merge(s[["game_id","home_team"]],on="game_id",validate="many_to_one")
    x["home"]=(x.team==x.home_team).astype(float)
    # Overall adjusted rating controls for strength of prior opponents.
    a=adjusted.loc[adjusted.split.eq("all")&adjusted.metric.isin(CORE)].copy()
    for side,teamcol in (("offense","team"),("defense","opponent_team")):
        p=a.loc[a.side.eq(side)].pivot(index=["season","week","team"],columns="metric",values="adjusted_rate").reset_index()
        p=p.rename(columns={"team":teamcol,**{k:"adj_"+side+"_"+k for k in p if k not in ("season","week","team")}})
        x=x.merge(p,on=["season","week",teamcol],how="left",validate="many_to_one")
    # Actual yards/rush efficiency are outcomes, never predictors.
    for target in ("designed_rush_epa","dropback_yards","designed_rush_yards"):
        p=facts.loc[facts.metric.eq(target)&facts.split.eq("all"),KEY+["numerator","denominator"]].copy()
        p["actual_"+target]=p.numerator/p.denominator.replace(0,np.nan)
        x=x.merge(p[KEY+["actual_"+target]],on=KEY,how="left",validate="one_to_one")
        targets.append("actual_"+target)
    targets+=["reg_points","reg_points_per_candidate"]
    return x,targets

def fit_predict(train,test,target,cols,pairs=()):
    use=[k for k in dict.fromkeys(cols) if k in train and train[k].notna().sum()>=30 and train[k].nunique()>1]
    if not use:raise ValueError("No usable predictors")
    im=SimpleImputer(strategy="median");sc=StandardScaler()
    a=sc.fit_transform(im.fit_transform(train[use]));b=sc.transform(im.transform(test[use]))
    # Interaction operands are centered/scaled on training only, and both main
    # effects are always present. Missing split estimates imply neutral product.
    lookup={k:i for i,k in enumerate(use)}
    prod_a=[];prod_b=[]
    for l,r in pairs:
        if l not in lookup or r not in lookup:continue
        i,j=lookup[l],lookup[r]
        prod_a.append(a[:,i]*a[:,j]*train[[l,r]].notna().all(axis=1).to_numpy())
        prod_b.append(b[:,i]*b[:,j]*test[[l,r]].notna().all(axis=1).to_numpy())
    if prod_a:
        # Extra shrinkage on interaction coefficients, relative to main effects.
        a=np.column_stack([a,.5*np.clip(np.column_stack(prod_a),-6,6)])
        b=np.column_stack([b,.5*np.clip(np.column_stack(prod_b),-6,6)])
    pred=Ridge(alpha=100).fit(a,train[target]).predict(b)
    return pred,len(use),len(prod_a)

def evaluate(x,targets):
    off=["off_"+f(k) for k in CORE]
    de=["def_"+f(k) for k in CORE]
    adj=[k for k in x if k.startswith("adj_")]
    pace=["own_"+k for k in PACE]+["opp_"+k for k in PACE]+["opp_def_"+k for k in PACE]
    core=["home"]+off+de+adj+pace
    allpairs=sum(PAIRS.values(),[])
    operands=list(dict.fromkeys(k for p in allpairs for k in p))
    main=core+operands
    models={"league":["home"],"offense_only":["home"]+off,"defense_only":["home"]+de,
            "additive_core":core,"additive_full":main}
    models.update({"interaction_"+k:main for k in PAIRS})
    models["interaction_all"]=main
    rows=[]
    for year in (2023,2024,2025,2026):
        for target in targets:
            tr=x.loc[x.season.between(2022,year-1)&x[target].notna()]
            te=x.loc[x.season.eq(year)&x[target].notna()]
            if len(tr)<200 or len(te)<100:continue
            for name,cols in models.items():
                pairs=allpairs if name=="interaction_all" else PAIRS.get(name.removeprefix("interaction_"),[]) if name.startswith("interaction_") else []
                p,n,k=fit_predict(tr,te,target,cols,pairs)
                z=te[KEY+["season","week","opponent_team"]].copy()
                z["target"]=target;z["variant"]=name;z["actual"]=te[target].to_numpy();z["pred"]=p
                z["features"]=n;z["interactions"]=k
                rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    x=x.copy();x["loss"]=abs(x.pred-x.actual)
    for (year,target),g in x.groupby(["season","target"]):
        b=g.loc[g.variant.eq("additive_full")].set_index(KEY).loss
        for name,v in g.groupby("variant"):
            v=v.set_index(KEY)
            if set(v.index)!=set(b.index):raise ValueError("Unmatched evaluation")
            d=(v.loss-b.reindex(v.index)).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),target=target,variant=name,team_games=len(v),mae=float(v.loss.mean()),delta_vs_additive_95=np.quantile(boot,[.025,.975]).tolist(),features=int(v.features.iloc[0]),interactions=int(v.interactions.iloc[0])))
    return rows

def selected(x):
    # Earlier OOS seasons only: select one interaction family per target if it
    # reduces average MAE versus the same main-effects model in BOTH seasons.
    rows=[]
    for target,g in x.groupby("target"):
        h=g.loc[g.season.isin([2024,2025])].assign(loss=lambda z:abs(z.pred-z.actual)).groupby(["season","variant"]).loss.mean().unstack()
        if len(h)!=2:continue
        b=h["additive_full"]
        candidates=[k for k in h if k.startswith("interaction_") and (h[k]<b).all()]
        name=min(candidates,key=lambda k:float((h[k]/b).mean())) if candidates else "additive_full"
        t=g.loc[g.season.eq(2026)&g.variant.isin([name,"additive_full"])].copy()
        t["loss"]=abs(t.pred-t.actual)
        r=t.groupby("variant").loss.mean()
        rows.append(dict(target=target,selected=name,prior_relative_mae=float((h[name]/b).mean()),test_mae=float(r[name]),test_additive_mae=float(r["additive_full"])))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/matchup_needle");out.mkdir(parents=True,exist_ok=True)
    years=list(range(2021,a.end+1));s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
    needed=set(f(k) for k in CORE+TACTICAL)
    needed|={k[4:] for pairs in PAIRS.values() for pair in pairs for k in pair if k.startswith(("off_","def_"))}
    needed|={f(k) for k in ("designed_rush_epa","dropback_yards","designed_rush_yards")}
    fs=[];regs=[]
    for year in years:
        q=pd.read_parquet(f"reports/football_facts/facts_{year}.parquet")
        fs.append(q.loc[q.role.eq("team")&(q.metric+"__"+q.split).isin(needed)])
        z=pd.read_parquet(f"reports/half_boundary/half_intervals_{year}.parquet")
        pts=z.groupby("game_id")[["home_points","away_points"]].sum().reset_index()
        sched=s.loc[s.season.eq(year),["game_id","home_team","away_team"]].merge(pts,on="game_id",validate="one_to_one")
        n=z.loc[z.kind.ne("opening")].groupby(["game_id","start_team"]).size().rename("n").reset_index().rename(columns={"start_team":"team"})
        for side in ("home","away"):
            r=sched[["game_id",side+"_team",side+"_points"]].rename(columns={side+"_team":"team",side+"_points":"reg_points"}).merge(n,on=KEY,validate="one_to_one")
            r["reg_points_per_candidate"]=r.reg_points/r.n;regs.append(r.drop(columns="n"))
    x,targets=make_table(pd.concat(fs,ignore_index=True),s,pd.read_parquet("reports/football_context/context_panel.parquet"),pd.read_parquet("reports/football_adjusted/adjusted_snapshots.parquet"),pd.concat(regs,ignore_index=True))
    v=evaluate(x,targets);r=summarize(v);sel=selected(v)
    v.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(sel).to_csv(out/"selected.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"selected":sel,"pairs":PAIRS,"limitations":["Historical facts can include overtime; regulation score and snap/drive targets separately defined. Regulation points per candidate includes non-offensive scores; not offensive drive efficiency.","Interactions are predictive associations, not causal mechanism; defensive allowed splits may proxy opponent choices. Prior rates with fewer than 30 observed opportunities missing. Fixed shrinkage and feature families exploratory. No verified pregame QB/roster.","2026 repeatedly examined; earlier-fold family selection is not untouched confirmation. Game bootstrap does not adjust for multiplicity or serial dependence. No production promotion."]},indent=2)+"\n")
    print("NEEDLE_SELECTED",json.dumps(sel),flush=True)
    print("NEEDLE_RESULTS",json.dumps([z for z in r if z["season"] in (2025,2026)]),flush=True)
if __name__=="__main__":main()
