"""Low-dimensional, sample-aware tactical contrasts for component research.
No promotion or wagering use. Predefined families and same test rows.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from football_research import build_panel
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

CONTRASTS={
"blitz_epa":("dropback_epa__blitz","dropback_epa__no_blitz"),
"motion_epa":("epa_per_play__is_motion_1","epa_per_play__is_motion_0"),
"play_action_epa":("epa_per_play__is_play_action_1","epa_per_play__is_play_action_0"),
"rpo_epa":("epa_per_play__is_rpo_1","epa_per_play__is_rpo_0"),
"screen_epa":("epa_per_play__is_screen_pass_1","epa_per_play__is_screen_pass_0"),
}
BASIC=["epa_per_play__all","dropback_epa__all","designed_rush_epa__all","dropback_rate__all","sack_rate__all","success_rate__all","qb_epa__all"]
IDENTITY=["is_motion_rate__all","is_play_action_rate__all","is_rpo_rate__all","shotgun_rate__all","no_huddle_rate__all","proe_pp__all","blitz_rate__all","n_pass_rushers_mean__all"]
KEY=["game_id","team"]
def shrink_contrast(a,b,na,nb,prior=40.):
    # Effective sample is bounded by the smaller comparison group.
    n=(na*nb)/(na+nb).replace(0,np.nan)
    return ((a-b)*n/(n+prior)).where(na.ge(10)&nb.ge(10))
def make_profiles(panel,prefix):
    p=panel.loc[panel.window.eq(8)]
    v=p.pivot(index=KEY,columns="feature",values="past_value")
    n=p.pivot(index=KEY,columns="feature",values="past_denominator")
    out=pd.DataFrame(index=v.index)
    for c in BASIC+IDENTITY:
        if c in v:out[prefix+c]=v[c]
    for label,(a,b) in CONTRASTS.items():
        if a in v and b in v:
            out[prefix+"contrast_"+label]=shrink_contrast(v[a],v[b],n[a],n[b])
    return out.reset_index()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--facts-dir",default="reports/football_facts");ap.add_argument("--context-dir",default="reports/football_context");ap.add_argument("--output-dir",default="reports/targeted_research");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(2021,a.end+1));s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
    f=pd.concat([pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet") for y in years],ignore_index=True)
    f=f.loc[f.role.eq("team")].copy()
    needed=set(BASIC+IDENTITY+[v for pair in CONTRASTS.values() for v in pair])
    f=f.loc[(f.metric+"__"+f.split).isin(needed)]
    off=make_profiles(build_panel(f,s),"off_")
    mirrored=f.copy();mirrored[["team","opponent_team"]]=mirrored[["opponent_team","team"]].to_numpy()
    de=make_profiles(build_panel(mirrored,s),"def_")
    ctx=pd.read_parquet(Path(a.context_dir)/"context_panel.parquet")
    # Each offense uses its own history and the upcoming opponent's defense.
    target_names=["actual_dropback_rate","actual_epa_per_play","actual_clock","regulation_snaps","scrimmage_drives","points"]
    pace_names=[c for c in ctx if c.endswith(("_snaps_8","_drives_8","_clock_8")) or c in ("snaps_8","drives_8","clock_8","neutral_clock_8")]
    x=ctx[KEY+["opponent_team","season"]+target_names+pace_names].merge(off,on=KEY,validate="one_to_one")
    x=x.merge(de.rename(columns={"team":"opponent_team"}),on=["game_id","opponent_team"],validate="one_to_one")
    basic=[c for c in x if c in ["off_"+v for v in BASIC]+["def_"+v for v in BASIC]]
    identity=[c for c in x if c in ["off_"+v for v in IDENTITY]+["def_"+v for v in IDENTITY]]
    contrasts=[c for c in x if "_contrast_" in c]
    rows=[]
    for year in range(2023,a.end+1):
        for target in target_names:
            tr=x.loc[x.season.between(2022,year-1)&x[target].notna()]
            te=x.loc[x.season.eq(year)&x[target].notna()]
            if len(tr)<200 or len(te)<100:continue
            families={"core":basic,"core_identity":basic+identity,"core_contrast":basic+contrasts,"core_pace":basic+pace_names,"core_all_targeted":basic+identity+contrasts+pace_names}
            for variant,cols in families.items():
                cols=list(dict.fromkeys(c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1))
                model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.)).fit(tr[cols],tr[target])
                pred=model.predict(te[cols])
                rows.append({"season":year,"target":target,"variant":variant,"features":len(cols),"team_games":len(te),"mae":float(np.abs(pred-te[target]).mean()),"naive_mae":float(np.abs(tr[target].mean()-te[target]).mean())})
    r=pd.DataFrame(rows);r.to_csv(out/"targeted_comparisons.csv",index=False)
    for target in target_names:
        print("TARGETED_2025",target,r.loc[r.season.eq(2025)&r.target.eq(target)].to_json(orient="records"),flush=True)
    (out/"method.json").write_text(json.dumps({"contrasts":CONTRASTS,"shrinkage":"effective n=na*nb/(na+nb), weight n/(n+40), each group min 10","limitations":["Descriptive unadjusted split differences; no causal interpretation.","Fixed alpha and shrinkage are research choices.","Paired teams in a game are correlated; use game-cluster uncertainty before promotion.","No future data or actual current game inputs; historical publication timestamps not archived."]},indent=2)+"\n")
if __name__=="__main__":main()
