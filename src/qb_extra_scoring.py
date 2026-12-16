"""Add mutually exclusive scramble yards and interceptions to existing QB paths.

Keep archived passing completions, yards and TDs unchanged. Allocate events
only among remaining QB dropbacks. Scramble TDs intentionally excluded until
other-TD paths can be reconciled; this is an incremental analytical score.
Also test earlier-year normalized residual interval calibration.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from football_roles import assign_qb
from data_join_audit import play_masks
from data_contract import normalize_teams
from regulation_prototype import prior
from script_player_execution import tail_games
from script_player_allocation import OTHER,UNKNOWN,crps
from joint_ppr_audit import KEY,DRAW,weighted_components,score_paths
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def ledger(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate plays")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    m=play_masks(p);q,_=assign_qb(p)
    p["actor_id"]=q.fillna(UNKNOWN)
    p["identified_completion"]=(m["target"]&p.complete_pass.eq(1)).fillna(False)
    p["scramble"]=(m["dropback"]&p.qb_scramble.eq(1)).fillna(False)
    p["interception"]=(m["pass_attempt"]&p.interception.eq(1)).fillna(False)
    a=p.loc[m["dropback"].fillna(False)&p.team.notna()&p.opponent_team.notna()].copy()
    if (a.scramble&a.interception).any() or (a.identified_completion&(a.scramble|a.interception)).any():raise ValueError("Conflicting QB event flags")
    a["scramble_yards"]=pd.to_numeric(a.yards_gained,errors="coerce").where(a.scramble,0)
    if not np.isfinite(a.scramble_yards.to_numpy(float)).all():raise ValueError("Unknown scramble yards")
    a["extra_points"]=.1*a.scramble_yards-2*a.interception.astype(int)
    return a[KEY+["season","week","opponent_team","identified_completion","scramble","interception","scramble_yards","extra_points"]].merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one").assign(gameday=lambda x:pd.to_datetime(x.gameday))

class Pools:
    def __init__(self,h):
        # Conditional on NOT being an identified completion, not on a
        # realized test-game failure. Sample whole event/yardage pairs.
        a=h.loc[~h.identified_completion].copy()
        cols=["scramble","interception","scramble_yards","extra_points"]
        self.league=a[cols].to_numpy(float)
        if not len(self.league):raise ValueError("No eligible historical events")
        self.off={k:tail_games(v,8)[cols].to_numpy(float) for k,v in a.groupby("team")}
        self.de={k:tail_games(v,8)[cols].to_numpy(float) for k,v in a.groupby("opponent_team")}
        self.actor={k:tail_games(v,16)[cols].to_numpy(float) for k,v in a.groupby("actor_id")}
    def sample(self,team,opp,actor,n,rng,personal):
        if n==0:return np.zeros(4)
        a=self.actor.get(actor,np.empty((0,4)))
        w=.6*len(a)/(len(a)+50) if personal and actor not in (OTHER,UNKNOWN) else 0.
        pools=[self.off.get(team,self.league),self.de.get(opp,self.league),a if len(a) else self.league]
        count=rng.multinomial(n,[(1-w)/2,(1-w)/2,w])
        return sum((p[rng.integers(len(p),size=k)].sum(axis=0) for p,k in zip(pools,count) if k),start=np.zeros(4))

def capacity(db,comp):
    a=np.asarray(db,float);b=np.asarray(comp,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any() or not np.equal(a,np.floor(a)).all() or not np.equal(b,np.floor(b)).all() or (b>a).any():raise ValueError("Invalid QB capacity")
    return (a-b).astype(int)

def evaluate(z,s,ex,player,paths,matched):
    p=player.loc[player.variant.eq("shared_game")&player.population.eq("dropbacks")]
    ex=ex.loc[ex.metric.eq("target_completions")]
    keys=["game_id","team"]
    p=p[DRAW+["opportunities"]].merge(ex[DRAW+["value"]],on=DRAW,validate="one_to_one",how="outer",indicator=True)
    if not p._merge.eq("both").all():raise ValueError("QB opportunity support mismatch")
    p["remaining"]=capacity(p.opportunities,p.value)
    lookup={(gid,team):g for (gid,team),g in p.groupby(keys,sort=False)}
    score=paths.set_index(DRAW)
    matches=matched.loc[matched.position.eq("QB")&matched.covered].set_index(KEY)
    truth=z.groupby(KEY).extra_points.sum()
    results=[];saved=[];audit=[]
    s=s.copy();s["gameday"]=pd.to_datetime(s.gameday)
    for (year,week),g in s.loc[s.game_id.isin(p.game_id)].groupby(["season","week"]):
        model=Pools(prior(z,year,week,g.gameday.min()))
        for r in g.itertuples(index=False):
            for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
                a=lookup[(r.game_id,team)]
                for pid,v in a.groupby("actor_id"):
                    v=v.sort_values("draw")
                    if len(v)!=64 or not np.array_equal(v.draw,np.arange(64)):raise ValueError("Invalid QB paths")
                    k=(r.game_id,team,pid)
                    if k not in matches.index:continue
                    m=matches.loc[k]
                    t=score.loc[(r.game_id,team,pid)].sort_index()
                    if len(t)!=64 or not np.array_equal(t.index,np.arange(64)):raise ValueError("Scoring path mismatch")
                    b=t.points.to_numpy(float);w=t.weight.to_numpy(float)
                    y=float(truth.get(k,0.));partial=float(m.partial_actual)+y
                    full=float(m.actual)
                    seed=72+sum((i+1)*ord(c) for i,c in enumerate("".join(k)))
                    variants={"base":b}
                    for name,personal in (("team_events",False),("player_events",True)):
                        rng=np.random.default_rng(seed)
                        d=np.stack([model.sample(team,opp,pid,int(n),rng,personal) for n in v.remaining])
                        if (d[:,:2].sum(axis=1)>v.remaining.to_numpy()).any():raise ValueError("Event capacity exceeded")
                        variants[name]=b+d[:,3]
                        audit.append(dict(season=int(year),game_id=r.game_id,team=team,actor_id=pid,variant=name,expected_scrambles=float(w@d[:,0]),expected_int=float(w@d[:,1]),expected_scramble_yards=float(w@d[:,2])))
                    for name,d in variants.items():
                        mu=float(w@d);spread=float(np.sqrt(w@np.square(d-mu)))
                        results.append(dict(season=int(year),week=int(week),game_id=r.game_id,team=team,actor_id=pid,variant=name,actual=full,partial_actual=partial,old_partial=float(m.partial_actual),actual_extra=y,direct=float(m.direct),mean=mu,sd=spread,mae=abs(mu-full),partial_mae=abs(mu-partial),crps=crps(d,w,partial)))
                        t=pd.DataFrame({"draw":np.arange(64),"points":d,"weight":w});t["game_id"]=r.game_id;t["team"]=team;t["actor_id"]=pid;t["variant"]=name;saved.append(t)
        print("QB_EXTRA_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(results),pd.concat(saved,ignore_index=True),pd.DataFrame(audit)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for year,g in x.groupby("season"):
        p=g.pivot(index=KEY,columns="variant",values=["mae","partial_mae","crps"])
        for loss in ("mae","partial_mae","crps"):
            for name in p[loss]:
                d=(p[loss][name]-p[loss].base).groupby(level="game_id").agg(["sum","count"])
                ix=rng.integers(len(d),size=(1000,len(d)));boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                rows.append(dict(season=int(year),loss=loss,variant=name,n=len(p),baseline=float(p[loss].base.mean()),error=float(p[loss][name].mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def interval_calibration(x):
    # Distribution calibration is a marginal interval overlay, not a new
    # coherent game simulation. Learn normalized absolute residuals in 2025;
    # use empirical finite-sample quantile with a minimum two-point scale.
    rows=[]
    for name,g in x.groupby("variant"):
        tr=g.loc[g.season.eq(2025)];te=g.loc[g.season.eq(2026)]
        if len(tr)<50 or te.empty:continue
        for target in ("actual","partial_actual"):
            scale=lambda z:np.maximum(2.,z.sd.to_numpy(float))
            e=abs(tr[target].to_numpy()-tr["mean"].to_numpy())/scale(tr)
            n=len(e);q=float(np.sort(e)[min(n-1,int(np.ceil((n+1)*.8))-1)])
            err=abs(te[target].to_numpy()-te["mean"].to_numpy());width=q*scale(te)
            rows.append(dict(variant=name,target=target,n=len(te),scale_multiplier=q,coverage80=float((err<=width).mean()),average_width=float(2*width.mean())))
    return rows

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/qb_extra_scoring");out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[]
    for y in range(2020,2027):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        fs.append(ledger(nfl.load_pbp([y]).select(CORE+["qtr"]).to_pandas(),s));ss.append(s)
    z=pd.concat(fs,ignore_index=True);s=pd.concat(ss,ignore_index=True)
    ex=pd.read_parquet("reports/script_execution/execution_draws.parquet");td=pd.read_parquet("reports/td_allocation/player_td_draws.parquet")
    paths,_=score_paths(weighted_components(ex,td),pd.read_parquet("reports/script_family_volume/family_draws.parquet"))
    m=pd.read_parquet("reports/joint_ppr_audit/matched_players.parquet")
    x,d,a=evaluate(z,s,ex,pd.read_parquet("reports/script_player/player_draws.parquet"),paths,m)
    r=summarize(x);intervals=interval_calibration(x)
    gap=x.loc[x.variant.eq("base")].groupby("season").apply(lambda g:pd.Series({"old_gap":float(abs(g.actual-g.old_partial).mean()),"new_gap":float(abs(g.actual-g.partial_actual).mean()),"direct_mae":float(abs(g.actual-g.direct).mean())}),include_groups=False).reset_index().to_dict("records")
    x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"qb_scoring_draws.parquet",index=False);a.to_csv(out/"events.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(intervals).to_csv(out/"intervals.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"intervals":intervals,"scoring_gap":gap,"limitations":["Original QB workload and completion paths unchanged. Scrambles and interceptions consume only remaining QB dropback slots, not explicitly modeled target/attempt/sack events. Historical joint event draws, no scramble TDs or fumbles, no overtime. No team score effect. Full official PPR and expanded partial truth separately evaluated.","Same matched historical QB cohort only; not availability-corrected. Calibration is an independent marginal interval overlay trained on 2025, not coherent game-path modification; no exchangeability guarantee across years. Exploratory fixed shrinkage and scoring convention (-2 interceptions). No production changes."]},indent=2)+"\n")
    print("QB_EXTRA_RESULTS",json.dumps(r),flush=True);print("QB_EXTRA_GAP",json.dumps(gap),flush=True);print("QB_EXTRA_INTERVALS",json.dumps(intervals),flush=True)
if __name__=="__main__":main()
