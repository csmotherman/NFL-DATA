"""Second-stage RB talent study: matched FTN context and contact evidence.
No direct OL grade. Contact measures are outcomes, not exogenous blocking
controls. Compare earlier-year metrics on identical later-year samples.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from scipy import sparse
from scipy.stats import spearmanr
from rb_talent_research import CONTEXT,clean_team,ngs_rates
from nfl_edge import configure_cache

KEY=["game_id","play_id"]
CONTACT=["rushing_yards_before_contact","rushing_yards_after_contact","rushing_broken_tackles"]
def join_ftn(p,raw):
    z=raw.rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"}).copy()
    fields=["n_defense_box","is_motion","is_rpo"]
    for k in fields:
        if k not in z:z[k]=np.nan
    z=z[KEY+fields];p=p.copy()
    for k in KEY:
        for f in (p,z):f[k]=f[k].astype("string").str.replace(r"\.0$","",regex=True)
    z=z.loc[z[KEY].notna().all(axis=1)&~z.duplicated(KEY,keep=False)]
    x=p.merge(z,on=KEY,how="left",validate="one_to_one")
    x["box"]=pd.to_numeric(x.n_defense_box,errors="coerce")
    x=x.loc[x.box.between(0,11)].copy()
    x["box_bin"]=x.box.astype(int).astype(str)
    x["motion_bin"]=x.is_motion.astype("string").fillna("unknown")
    x["rpo_bin"]=x.is_rpo.astype("string").fillna("unknown")
    x["box_direction"]=x.box_bin+"_"+x.direction
    return x

def effects(a,context,env,player_penalty=100.,env_penalty=250.):
    groups=[context]+([env] if env else [])+[["player_id"]]
    penalties=[20.]+([env_penalty] if env else [])+[player_penalty]
    blocks=[];enc=[]
    for cols,p in zip(groups,penalties):
        e=OneHotEncoder(handle_unknown="ignore");blocks.append(e.fit_transform(a[cols].astype(str))/np.sqrt(p));enc.append(e)
    X=sparse.hstack(blocks,format="csr")
    m=Ridge(alpha=1.,solver="lsqr",tol=1e-7).fit(X,a.yards.to_numpy(float))
    n=len(enc[-1].categories_[0])
    return pd.Series(m.coef_[-n:]/np.sqrt(player_penalty),index=enc[-1].categories_[0])

def contact_join(raw,players,box):
    # ID crosswalk only; ambiguous or missing mappings never name-matched.
    gc=next((c for c in ("gsis_id","player_id") if c in players),None)
    pc=next((c for c in ("pfr_id","pfr_player_id") if c in players),None)
    if gc is None or pc is None:raise ValueError("Missing player ID crosswalk: "+str(list(players.columns)))
    m=players[[pc,gc]].dropna().drop_duplicates().rename(columns={pc:"pfr_player_id",gc:"player_id"})
    m=m.loc[~m.duplicated("pfr_player_id",keep=False)&~m.duplicated("player_id",keep=False)]
    a=raw.loc[raw.game_id.isin(box.game_id)].copy();a["team"]=clean_team(a.team)
    a=a.merge(m,on="pfr_player_id",how="left",validate="many_to_one")
    key=["game_id","team","player_id"]
    a=a.loc[a.player_id.notna()&~a.duplicated(key,keep=False)]
    b=box.loc[box.position.isin(["RB","HB","FB"])&box.carries.gt(0),key+["season","week","carries","rushing_yards"]].rename(columns={"carries":"official_carries"})
    if b.duplicated(key).any():raise ValueError("Duplicate official stats")
    a=a[key+["carries"]+CONTACT].merge(b,on=key,validate="one_to_one")
    for col in ["carries","official_carries","rushing_yards"]+CONTACT:a[col]=pd.to_numeric(a[col],errors="coerce")
    good=a[CONTACT].notna().all(axis=1)&a.carries.eq(a.official_carries)&(a[CONTACT[0]]+a[CONTACT[1]]-a.rushing_yards).abs().le(1)&a[CONTACT[2]].ge(0)
    return a.loc[good].copy(),dict(official_carries=float(b.official_carries.sum()),matched_carries=float(a.loc[good,"carries"].sum()),matched_games=int(good.sum()),mapped_rows=len(a))

def contact_rates(a):
    if a.empty:return pd.DataFrame(columns=["contact_n","before","after","broken"])
    g=a.groupby("player_id")[["carries"]+CONTACT].sum()
    return pd.DataFrame(dict(contact_n=g.carries,before=g[CONTACT[0]]/g.carries,after=g[CONTACT[1]]/g.carries,broken=g[CONTACT[2]]/g.carries))

def profile(p,n,c):
    g=p.groupby("player_id").agg(n=("yards","size"),raw=("yards","mean"),epa=("epa","mean"),success=("success","mean"),box=("box","mean"))
    g["shrunk"]=(g.raw-p.yards.mean())*g.n/(g.n+100)
    g["context"]=effects(p,CONTEXT,[])
    g["team_context"]=effects(p,CONTEXT,["offense","defense"])
    expanded=CONTEXT+["box_bin","motion_bin","rpo_bin","box_direction"]
    g["ftn_context"]=effects(p,expanded,[])
    g["ftn_team"]=effects(p,expanded,["offense","defense"])
    q=p.assign(off_game=p.game_id+"_"+p.team)
    g["ftn_same_game"]=effects(q,expanded,["off_game","defense"],env_penalty=25.)
    g["heavy_box_share"]=p.assign(heavy=p.box.ge(8)).groupby("player_id").heavy.mean()
    g["heavy_box_ypc"]=p.loc[p.box.ge(8)].groupby("player_id").yards.mean()
    g["heavy_box_n"]=p.loc[p.box.ge(8)].groupby("player_id").yards.size()
    g["team"]=p.groupby("player_id").team.agg(lambda z:z.value_counts().index[0])
    g["team_n"]=p.groupby("player_id").team.nunique()
    return g.join(ngs_rates(n)).join(contact_rates(c))

def compare(profiles):
    rows=[];details=[]
    predictors=["raw","shrunk","context","team_context","ftn_context","ftn_team","ftn_same_game","ryoe","after","broken"]
    for y in range(2022,2026):
        a=profiles[y];b=profiles[y+1]
        v=a.join(b,lsuffix="_old",rsuffix="_new",how="inner")
        v=v.loc[v.n_old.ge(80)&v.n_new.ge(80)].copy()
        v["mover"]=v.team_old.ne(v.team_new)&v.team_n_old.eq(1)&v.team_n_new.eq(1)
        v["year"]=y;details.append(v.reset_index())
    z=pd.concat(details,ignore_index=True)
    for outcome in ("raw_new","ryoe_new","after_new","broken_new"):
        for names in (predictors[:7],predictors):
            for cohort,h in (("all",z),("movers",z.loc[z.mover])):
                cols=[k+"_old" for k in names]
                g=h.dropna(subset=cols+[outcome]).copy()
                if outcome=="ryoe_new":g=g.loc[g.ngs_n_new.ge(80)]
                if outcome in ("after_new","broken_new"):g=g.loc[g.contact_n_new.ge(80)]
                if "ryoe" in names:g=g.loc[g.ngs_n_old.ge(80)&g.contact_n_old.ge(80)]
                if len(g)<10:continue
                # Correlations pooled from within-year ranks; fixed matched support.
                ranks=g.groupby("year")[cols+[outcome]].rank(pct=True)
                for k in cols:
                    rho=spearmanr(ranks[k],ranks[outcome]).statistic
                    rows.append(dict(sample="all_sources" if "ryoe" in names else "pbp_ftn",cohort=cohort,target=outcome,predictor=k,n=len(g),rho=float(rho) if np.isfinite(rho) else None))
    return pd.DataFrame(rows),z

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/rb_context_contact");out.mkdir(parents=True,exist_ok=True)
    p=pd.read_parquet("reports/rb_talent/plays.parquet");n=pd.read_parquet("reports/rb_talent/ngs_matched.parquet")
    base=pd.read_csv("reports/rb_talent/rankings.csv")
    players=nfl.load_players().to_pandas()
    profiles={};coverage=[];contacts=[]
    for y in range(2022,2027):
        src=p.loc[p.season.eq(y)]
        x=join_ftn(src,nfl.load_ftn_charting([y]).to_pandas())
        box=nfl.load_player_stats([y],summary_level="week").to_pandas()
        box=box.loc[box.game_id.isin(src.game_id)].copy();box["team"]=clean_team(box.team)
        c,a=contact_join(nfl.load_pfr_advstats([y],stat_type="rush",summary_level="week").to_pandas(),players,box)
        contacts.append(c);profiles[y]=profile(x,n.loc[n.season.eq(y)],c)
        report=dict(season=y,all_carries=len(src),ftn_carries=len(x),**a);coverage.append(report);print("RB_CONTACT_SOURCE",json.dumps(report),flush=True)
    r,z=compare(profiles)
    current=profiles[2026].reset_index().merge(base[["player_id","name","rank","adjusted_yards"]],on="player_id",how="left",validate="one_to_one")
    current["ftn_rank"]=current.ftn_team.where(current.n.ge(100)).rank(ascending=False,method="min")
    current=current.sort_values("ftn_rank")
    current.to_csv(out/"rankings.csv",index=False);r.to_csv(out/"matched_portability.csv",index=False);z.to_parquet(out/"validation_pairs.parquet",index=False)
    pd.concat(contacts,ignore_index=True).to_parquet(out/"contact_matched.parquet",index=False)
    (out/"report.json").write_text(json.dumps({"coverage":coverage,"limitations":["FTN matched carries only; 2026 partial coverage, no zero imputation. Box and run labels can be influenced by player reputation and play design. Team effects are not direct OL grades. PFR contact yardage is a realized outcome, not independent blocking quality. Only exact PFR-to-GSIS IDs and reconciled official carries/contact yards accepted.","Annual independent fits, fixed penalties, no causal identification. Matched source intersection can select healthier and higher-volume players. Movers small sample. Correlations on future outcomes descriptive, not prospective model validation. No final composite or production change."]},indent=2)+"\n")
    print("RB_CONTACT_VALIDATION",r.to_json(orient="records"),flush=True)
    print("RB_CONTACT_RANK",current.loc[current.n.ge(100)].head(25).to_json(orient="records"),flush=True)
if __name__=="__main__":main()
