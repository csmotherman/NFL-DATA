"""Position-specific full-PPR matchup ablation on point-in-time player candidates.

Uses weekly nflverse box-score PPR, not simulated analytical yardage. Candidates
are generated from earlier team games; no current target/active status filters.
A missing current team-player stat row is zero recorded production for that
team, not proof of inactive status. Transfers/rookies can be missed.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from data_contract import normalize_teams
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

POS=["QB","RB","WR","TE"]
STATS=["fantasy_points_ppr","targets","carries","attempts","receptions","receiving_yards","rushing_yards","passing_yards"]
KEY=["game_id","team"]
HIST=[m+"_"+str(w) for w in (3,8) for m in STATS]
OWN=["epa_per_play_8","dropback_epa_8","designed_rush_epa_8","dropback_rate_8","snaps_8","drives_8","neutral_clock_8"]
DEF=["opp_def_"+k for k in OWN]+["opp_def_sack_rate_8"]
TACT=["opp_def_is_motion_rate_8","opp_def_shotgun_rate_8","opp_def_no_huddle_rate_8"]
# Box-score PPR includes the source scoring convention, including turnovers.
def prepare(p,s):
    p=normalize_teams(p.copy())
    need=set(KEY+["player_id","position"]+STATS)
    if need-set(p):raise ValueError("Missing stats fields "+str(sorted(need-set(p))))
    p=p.loc[p.game_id.isin(s.game_id)&p.position.isin(POS)&p.player_id.notna(),KEY+["player_id","position"]+STATS].copy()
    if p.duplicated(KEY+["player_id"]).any():raise ValueError("Duplicate weekly stats")
    for k in STATS:p[k]=pd.to_numeric(p[k],errors="coerce").astype(float)
    if p.fantasy_points_ppr.isna().any():raise ValueError("Unknown PPR outcome")
    # Null role counts are source absence rather than an observed target count.
    # Require all retained opportunity/yardage fields to be observed.
    if p[STATS].isna().any().any():raise ValueError("Unexpected null stat fields")
    return p

def teams(s):
    parts=[]
    for a,b in (("home","away"),("away","home")):
        z=s[["game_id","season","week","gameday",a+"_team",b+"_team"]].rename(columns={a+"_team":"team",b+"_team":"opponent_team"})
        z["home"]=int(a=="home");parts.append(z)
    x=pd.concat(parts,ignore_index=True);x["gameday"]=pd.to_datetime(x.gameday)
    if x.duplicated(KEY).any():raise ValueError("Duplicate team games")
    return x

def earlier(g,year,week,cut):
    return g.loc[g.gameday.lt(cut)&g.season.ge(year-1)&((g.season<year)|(g.season.eq(year)&g.week.lt(week)))]

def position_panel(p,t):
    grid=t.merge(pd.DataFrame({"position":POS}),how="cross")
    totals=p.groupby(KEY+["position"]).fantasy_points_ppr.sum().rename("group_ppr").reset_index()
    if set(map(tuple,t[KEY].to_numpy()))-set(map(tuple,p[KEY].drop_duplicates().to_numpy())):raise ValueError("Missing source team-game")
    x=grid.merge(totals,on=KEY+["position"],how="left",validate="one_to_one");x["group_ppr"]=x.group_ppr.fillna(0.)
    # Expected production of the entire position group, known before the game.
    out=[]
    for (year,week),g in x.groupby(["season","week"]):
        h=earlier(x,year,week,g.gameday.min()).sort_values(["gameday","game_id"])
        a=h.groupby(["team","position"],sort=False).tail(8).groupby(["team","position"]).group_ppr.agg(["mean","count"]).reset_index()
        a["expected_group"]=a["mean"].where(a["count"].ge(3))
        z=g.merge(a[["team","position","expected_group"]],on=["team","position"],how="left",validate="many_to_one")
        z["group_residual"]=z.group_ppr-z.expected_group;out.append(z)
    return pd.concat(out,ignore_index=True)

def build_panel(p,t,context):
    g=position_panel(p,t)
    context=context[KEY+OWN+DEF+TACT].copy()
    # Context contains only audited lag features; no actual current game state.
    c=context.set_index(KEY)
    p=p.merge(t[KEY+["season","week","gameday","opponent_team"]],on=KEY,validate="many_to_one")
    rows=[]
    for (year,week),test in t.loc[t.season.ge(2022)].groupby(["season","week"]):
        cut=test.gameday.min();h=earlier(t,year,week,cut);hp=earlier(p,year,week,cut);hg=earlier(g,year,week,cut)
        posleague=hg.groupby("position").group_ppr.mean().to_dict()
        current=p.loc[p.game_id.isin(test.game_id)]
        for r in test.itertuples(index=False):
            recent=h.loc[h.team.eq(r.team)].sort_values(["gameday","game_id"]).tail(8)
            if len(recent)<3:continue
            gids=recent.game_id.tolist();a=hp.loc[hp.team.eq(r.team)&hp.game_id.isin(gids)]
            if a.empty:continue
            # Position is the last earlier recorded position; never read current role.
            roster=a.sort_values(["gameday","game_id"]).drop_duplicates("player_id",keep="last")[["player_id","position"]]
            stat3=a.loc[a.game_id.isin(gids[-3:])].groupby("player_id")[STATS].sum()/3
            stat8=a.groupby("player_id")[STATS].sum()/len(gids)
            d=hg.loc[hg.opponent_team.eq(r.opponent_team)].sort_values(["gameday","game_id"])
            truth=current.loc[current.game_id.eq(r.game_id)&current.team.eq(r.team)].set_index("player_id")
            cv=c.loc[(r.game_id,r.team)].to_dict() if (r.game_id,r.team) in c.index else {}
            profiles={}
            for pos in POS:
                z=d.loc[d.position.eq(pos)].tail(8)
                n=len(z);v=z.group_residual.dropna()
                profiles[pos]={"raw_dvp":float((z.group_ppr.sum()+4*posleague.get(pos,0))/(n+4)),"adjusted_dvp":float(v.sum()/(len(v)+4)),"dvp_games":n}
            for q in roster.itertuples(index=False):
                v3=stat3.loc[q.player_id] if q.player_id in stat3.index else pd.Series(0.,index=STATS)
                v8=stat8.loc[q.player_id]
                # Prespecified startable population based on prior workload only.
                threshold={"QB":15,"RB":7,"WR":4,"TE":3}[q.position]
                usage=v3.attempts if q.position=="QB" else v3.targets+v3.carries
                if usage<threshold:continue
                row=dict(game_id=r.game_id,team=r.team,opponent_team=r.opponent_team,season=int(year),week=int(week),home=r.home,player_id=q.player_id,position=q.position,
                    actual=float(truth.loc[q.player_id,"fantasy_points_ppr"]) if q.player_id in truth.index else 0.,recorded=bool(q.player_id in truth.index),**cv,**profiles[q.position])
                row.update({k+"_3":float(v3[k]) for k in STATS});row.update({k+"_8":float(v8[k]) for k in STATS});rows.append(row)
        print("PPR_PANEL_WEEK",year,week,len(test),flush=True)
    return pd.DataFrame(rows)

def predict(tr,te,cols):
    use=[k for k in dict.fromkeys(cols) if k in tr and tr[k].notna().sum()>=30 and tr[k].nunique()>1]
    if not use:raise ValueError("No usable features")
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100)).fit(tr[use],tr.actual).predict(te[use])

def evaluate(x):
    rows=[]
    usage=[k for k in HIST if k.startswith(("targets_","carries_","attempts_"))]
    production=[k for k in HIST if k not in usage]
    base=["home"]+usage+production+OWN
    variants={"recent_points":["fantasy_points_ppr_3","fantasy_points_ppr_8"],"usage":usage,"player":usage+production,
              "environment":base,"raw_dvp":base+["raw_dvp"],"adjusted_dvp":base+["adjusted_dvp"],
              "defense_epa":base+DEF,"defense_all":base+DEF+TACT+["raw_dvp","adjusted_dvp"]}
    for pos,g in x.groupby("position"):
        for year in (2024,2025,2026):
            tr=g.loc[g.season.lt(year)];te=g.loc[g.season.eq(year)]
            if len(tr)<100 or len(te)<50:continue
            for name,cols in variants.items():
                z=te[KEY+["season","week","player_id","position","actual","recorded","raw_dvp","adjusted_dvp"]].copy()
                z["variant"]=name;z["pred"]=predict(tr,te,cols);rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,pos),g in x.groupby(["season","position"]):
        p=g.pivot(index=["game_id","team","player_id"],columns="variant",values="pred")
        a=g.loc[g.variant.eq("environment")].set_index(["game_id","team","player_id"]).reindex(p.index)
        for name in p:
            err=p[name]-a.actual;base=p.environment-a.actual
            d=(abs(err)-abs(base)).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),position=pos,variant=name,n=len(a),mae=float(abs(err).mean()),rmse=float(np.sqrt(np.square(err).mean())),delta_mae_95=np.quantile(boot,[.025,.975]).tolist(),mean_abs_adjustment=float(abs(p[name]-p.environment).mean()),recorded_rate=float(a.recorded.mean())))
    return rows

def contrasts(x):
    rows=[]
    # Tercile cutoffs from earlier held-out seasons, no current outcomes.
    for pos,g in x.loc[x.variant.eq("environment")].groupby("position"):
        for year in (2025,2026):
            h=g.loc[g.season.lt(year)];t=g.loc[g.season.eq(year)].copy()
            if h.empty or t.empty:continue
            for col in ("raw_dvp","adjusted_dvp"):
                lo,hi=h[col].quantile([1/3,2/3]);t["residual"]=t.actual-t.pred
                a=t.loc[t[col].le(lo),"residual"];b=t.loc[t[col].ge(hi),"residual"]
                if len(a) and len(b):rows.append(dict(season=year,position=pos,metric=col,tough_n=len(a),easy_n=len(b),tough_residual=float(a.mean()),easy_residual=float(b.mean()),spread=float(b.mean()-a.mean())))
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("--end",type=int,required=True);args=a.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/fantasy_matchup");out.mkdir(parents=True,exist_ok=True)
    ps=[];ts=[]
    for y in range(2021,args.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        ps.append(prepare(nfl.load_player_stats([y],summary_level="week").to_pandas(),s));ts.append(teams(s))
    x=build_panel(pd.concat(ps,ignore_index=True),pd.concat(ts,ignore_index=True),pd.read_parquet("reports/football_context/context_panel.parquet"))
    v=evaluate(x);r=summarize(v);z=contrasts(v)
    x.to_parquet(out/"panel.parquet",index=False);v.to_parquet(out/"predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(z).to_csv(out/"terciles.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"terciles":z,"limitations":["Source PPR scoring; candidates defined by prior team usage, missing stat rows zero recorded production not confirmed inactives; new starters and transfers may be missed. No pregame injury or depth chart adjustment.","Historical data may be revised. Defensive residuals subtract the opposing position group's earlier eight-game average, not individual causal effects. Fixed shrinkage, workload thresholds and model penalty exploratory.","Annual prior-only folds, game bootstrap ignores player serial dependence and multiplicity. Terciles use earlier held-out samples; descriptive residual spreads not causal. No production promotion."]},indent=2)+"\n")
    print("FANTASY_MATCHUP_RESULTS",json.dumps(r),flush=True);print("FANTASY_MATCHUP_TERCILES",json.dumps(z),flush=True)
if __name__=="__main__":main()
