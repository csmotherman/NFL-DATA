"""Personnel-aware player paths: matched historical vs updated workloads.
Reuse archived team opportunity and allocated TD totals. Preserve team counts
while transporting a fraction of skill-player slots to chart-conditioned shares.
Both arms re-simulate execution and scoring with identical model definitions.
No live injuries in 2025–26; chart membership is not confirmed availability.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import kickoff_utc
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from football_facts import CORE
from player_opportunity_research import opportunity_ledger
from personnel_redistribution import prepare_chart,chart_at,chart_adjust,role_prior,base_distribution,norm
from script_player_allocation import OTHER,UNKNOWN,crps
from script_player_execution import outcomes,Execution,simulate,QB,TARGET,RUN
from script_touchdown_allocation import allocate_td
from qb_extra_scoring import ledger as extra_ledger,Pools
from regulation_prototype import prior
from joint_ppr_audit import MODELS

KEY=["game_id","team","actor_id"]
ROLES=(QB,TARGET,RUN)

def counts(g):
    v=g.pivot(index="draw",columns="actor_id",values="opportunities").sort_index()
    a=v.to_numpy(float)
    if len(v)!=64 or not np.array_equal(v.index,np.arange(64)) or not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.floor(a)).all():raise ValueError("Invalid workload paths")
    return v.astype(int)

def transport(c,w,q,rng):
    # Expected slot-level transition from weighted historical share to q.
    # Keep slots when possible; only displaced mass moves to deficit actors.
    c=np.asarray(c,int);q=norm(q)
    total=w@c.sum(axis=1)
    if total<=0:return c.copy()
    p=(w@c)/total
    keep=np.minimum(1,np.divide(q,p,out=np.ones_like(p),where=p>0))
    dest=np.maximum(q-p,0)
    if dest.sum()<1e-12:return c.copy()
    retained=rng.binomial(c,keep)
    out=retained+np.stack([rng.multinomial(int(n),norm(dest)) for n in (c-retained).sum(axis=1)])
    if not np.array_equal(out.sum(axis=1),c.sum(axis=1)):raise ValueError("Transport lost opportunities")
    return out

def as_long(ids,arrays):
    frames=[]
    for role in ROLES:
        x=pd.DataFrame(arrays[role],columns=ids[role]);x["draw"]=np.arange(64)
        x=x.melt(id_vars="draw",var_name="actor_id",value_name="opportunities");x["population"]=role;frames.append(x)
    return pd.concat(frames,ignore_index=True)

def scoring(ids,execution,arrays,team,opp,td,extra,rng):
    support=sorted(set().union(*[set(a) for a in ids.values()]))
    y=np.zeros((64,len(support)))
    def add(role,v):
        for j,pid in enumerate(ids[role]):y[:,support.index(pid)]+=v[:,j]
    add(TARGET,execution[TARGET][:,:,0]+.1*execution[TARGET][:,:,1])
    add(RUN,.1*execution[RUN][:,:,0])
    add(QB,.04*execution[QB][:,:,1])
    short=np.zeros((64,2),int)
    for i in range(64):
        pass_n=min(int(td[i,0]),int(execution[TARGET][i,:,0].sum()))
        run_n=min(int(td[i,1]),int(arrays[RUN][i].sum()))
        short[i]=[td[i,0]-pass_n,td[i,1]-run_n]
        a,_=allocate_td(execution[TARGET][i,:,0],pass_n,rng)
        b,_=allocate_td(execution[QB][i,:,0],pass_n,rng)
        d,_=allocate_td(arrays[RUN][i],run_n,rng)
        if a.sum()!=b.sum() or a.sum()+short[i,0]!=td[i,0] or d.sum()+short[i,1]!=td[i,1]:raise ValueError("TD mass mismatch")
        for role,v,k in ((TARGET,a,6),(QB,b,4),(RUN,d,6)):
            for j,pid in enumerate(ids[role]):y[i,support.index(pid)]+=k*v[j]
        rem=arrays[QB][i]-execution[QB][i,:,0].astype(int)
        if (rem<0).any():raise ValueError("QB completion capacity")
        for j,pid in enumerate(ids[QB]):
            v=extra.sample(team,opp,pid,int(rem[j]),rng,False)
            y[i,support.index(pid)]+=v[3]
    return support,y,short

def main():
    configure_cache(Path(".nfl_cache"));out=Path("reports/personnel_joint");out.mkdir(parents=True,exist_ok=True)
    schedules=[];ledgers=[];ts=[];rs=[];extras=[];chart={};box=[]
    for year in range(2023,2027):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()].copy()
        s["gameday"]=pd.to_datetime(s.gameday);s["kickoff"]=kickoff_utc(s);schedules.append(s)
        p=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+["qtr","receiving_yards"]))).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)]
        l,_=opportunity_ledger(p.loc[p.qtr.between(1,4)]);ledgers.append(l.merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one"))
        o=outcomes(p,s);ts.append(o[TARGET]);rs.append(o[RUN]);extras.append(extra_ledger(p,s))
        if year>=2025:
            chart[year]=prepare_chart(nfl.load_depth_charts([year]).to_pandas())
            from data_contract import normalize_teams
            b=normalize_teams(nfl.load_player_stats([year],summary_level="week").to_pandas())
            box.append(b.loc[b.game_id.isin(s.game_id)&b.player_id.notna(),["game_id","team","player_id","fantasy_points_ppr"]].rename(columns={"player_id":"actor_id","fantasy_points_ppr":"actual"}))
    s=pd.concat(schedules,ignore_index=True);l=pd.concat(ledgers,ignore_index=True)
    t=pd.concat(ts,ignore_index=True);r=pd.concat(rs,ignore_index=True);e=pd.concat(extras,ignore_index=True)
    truth=pd.concat(box,ignore_index=True)
    if truth.duplicated(KEY).any():raise ValueError("Duplicate official PPR")
    truth=truth.set_index(KEY).actual
    old=pd.read_parquet("reports/script_player/player_draws.parquet");old=old.loc[old.variant.eq("shared_game")]
    qb=pd.read_parquet("reports/qb_workload/qb_draws.parquet");qb=qb.loc[qb.variant.eq("rank_scenarios")]
    f=pd.read_parquet("reports/script_family_volume/family_draws.parquet");f=f.loc[f.variant.eq("context_units")]
    td=pd.read_parquet("reports/td_allocation/player_td_draws.parquet");td=td.loc[td.role.isin(["receptions","designed_rushes"])]
    td=td.groupby(["game_id","team","draw","role"]).touchdowns.sum().unstack()
    direct=pd.read_parquet("reports/fantasy_matchup/predictions.parquet");direct=direct.loc[direct.variant.eq(direct.position.map(MODELS))].rename(columns={"player_id":"actor_id","pred":"direct"})
    direct=direct.set_index(KEY)
    ol={(g,a,p):counts(v) for (g,a,p),v in old.groupby(["game_id","team","population"],sort=False)}
    ql={(g,a):counts(v) for (g,a),v in qb.groupby(["game_id","team"],sort=False)}
    fl={g:v.sort_values("draw") for g,v in f.groupby("game_id",sort=False)}
    rank_rows=[];results=[];audits=[];saved=[]
    for (year,week),games in s.loc[s.game_id.isin(fl)&s.season.ge(2025)].groupby(["season","week"]):
        cut=games.gameday.min();h=prior(l,year,week,cut);h=h.loc[h.season.ge(year-1)]
        rh=pd.DataFrame(rank_rows,columns=["season","week","gameday","population","position","rank","share"])
        if len(rh):rh=prior(rh,year,week,cut);rh=rh.loc[rh.season.ge(year-1)]
        models={TARGET:Execution(prior(t,year,week,cut)),RUN:Execution(prior(r,year,week,cut))}
        ep=Pools(prior(e,year,week,cut))
        for match in games.itertuples(index=False):
            ff=fl[match.game_id];w=ff.weight.to_numpy(float)
            if len(w)!=64 or (w<0).any() or not np.isclose(w.sum(),1):raise ValueError("Invalid path weights")
            for team,opp in ((match.home_team,match.away_team),(match.away_team,match.home_team)):
                key=(match.game_id,team)
                ch,status=chart_at(chart[year],team,match.kickoff-pd.Timedelta(hours=1))
                ids={};base={};new={};new_players=set()
                seed=42+sum((i+1)*ord(v) for i,v in enumerate(match.game_id+team))
                rng=np.random.default_rng(seed)
                for role in ROLES:
                    b=ol[key+(role,)]
                    if role==QB:
                        q=ql[key];support=sorted(set(b.columns)|set(q.columns))
                        ids[role]=support;base[role]=b.reindex(columns=support,fill_value=0).to_numpy(int);new[role]=q.reindex(columns=support,fill_value=0).to_numpy(int)
                    else:
                        eligible={p for p,(pos,rank) in ch.items() if pos in (("RB","WR","TE") if role==TARGET else ("QB","RB","WR","TE"))}
                        support=sorted((set(b.columns)|eligible)-{OTHER})+[OTHER]
                        ids[role]=support;new_players|=eligible-set(b.columns)
                        base[role]=b.reindex(columns=support,fill_value=0).to_numpy(int)
                        hh=h.loc[h.team.eq(team)&h.population.eq(role)]
                        gids=hh[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).tail(16).game_id.tolist()
                        hh=hh.loc[hh.game_id.isin(gids)]
                        h3=hh.loc[hh.game_id.isin(gids[-3:])]
                        hist=sorted(set(b.columns)-{OTHER})
                        p=base_distribution(h3.groupby("actor_id").opportunities.sum(),hist,support)
                        removed=np.zeros(len(support),bool)
                        positions=np.array([ch.get(pid,("UNKNOWN",0))[0] for pid in support])
                        q=chart_adjust(p,support,ch,positions,hh,hist,removed)
                        if role==TARGET:q=role_prior(q,support,ch,removed,rh,role)
                        new[role]=transport(base[role],w,q,rng) if ch else base[role].copy()
                        # Current outcomes only stored as future rank donors.
                        act=l.loc[l.game_id.eq(match.game_id)&l.team.eq(team)&l.population.eq(role)].groupby("actor_id").opportunities.sum()
                        for pid in eligible:
                            pos,rank=ch[pid]
                            if act.sum()>0:rank_rows.append(dict(season=int(year),week=int(week),gameday=match.gameday,population=role,position=pos,rank=min(rank,4),share=float(act.get(pid,0)/act.sum())))
                    if not np.array_equal(base[role].sum(axis=1),new[role].sum(axis=1)):raise ValueError("Team workload changed")
                totals=td.loc[key].sort_index()[["receptions","designed_rushes"]].to_numpy(int)
                if len(totals)!=64:raise ValueError("Missing TD paths")
                variants={}
                for name,arr in (("historical",base),("personnel",new)):
                    support,ex=simulate(as_long(ids,arr),team,opp,models,np.random.default_rng(seed+1),True)
                    aligned={role:arr[role][:,[ids[role].index(pid) for pid in support[role]]] for role in ROLES}
                    pid,points,short=scoring(support,ex,aligned,team,opp,totals,ep,np.random.default_rng(seed+2))
                    variants[name]=(pid,points)
                    audits.append(dict(season=int(year),game_id=key[0],team=team,variant=name,chart_status=status,new_candidates=len(new_players),unallocated_pass=float(w@short[:,0]),unallocated_run=float(w@short[:,1])))
                if variants["historical"][0]!=variants["personnel"][0]:raise ValueError("Different support")
                pid=variants["historical"][0]
                # Direct-model cohort selected entirely pregame. Also report
                # newly named chart candidates separately (including zeros).
                for j,a in enumerate(pid):
                    k=key+(a,)
                    if a in (OTHER,UNKNOWN):continue
                    has=k in direct.index
                    if not has and a not in new_players:continue
                    pos=direct.loc[k,"position"] if has else ch.get(a,("UNKNOWN",0))[0]
                    if pos not in ("QB","RB","WR","TE"):continue
                    actual=float(truth.get(k,0.))
                    if not np.isfinite(actual):raise ValueError("Missing recorded PPR")
                    if has and not np.isclose(actual,direct.loc[k,"actual"]):raise ValueError("Official PPR changed")
                    for name,(_,v) in variants.items():
                        x=v[:,j];mu=float(w@x)
                        results.append(dict(season=int(year),week=int(week),game_id=key[0],team=team,actor_id=a,position=pos,variant=name,cohort="direct" if has else "new_chart",actual=actual,recorded=k in truth.index,pred=mu,direct=float(direct.loc[k,"direct"]) if has else np.nan,mae=abs(mu-actual),crps=crps(x,w,actual)))
                        if name=="personnel":
                            saved.append(pd.DataFrame(dict(game_id=key[0],team=team,actor_id=a,draw=np.arange(64),points=x,weight=w)))
        print("PERSONNEL_JOINT_WEEK",year,week,len(games),flush=True)
    x=pd.DataFrame(results);a=pd.DataFrame(audits);d=pd.concat(saved,ignore_index=True)
    expected=direct.loc[direct.index.get_level_values("game_id").isin(x.game_id.unique())]
    observed=x.loc[x.cohort.eq("direct")&x.variant.eq("historical")].set_index(KEY)
    missing=expected.index.difference(observed.index)
    print("PERSONNEL_JOINT_COHORT",json.dumps({"direct_expected":len(expected),"direct_matched":len(observed),"direct_missing":len(missing)}),flush=True)
    if len(missing):expected.loc[missing].reset_index().to_csv(out/"missing_direct_candidates.csv",index=False)
    rows=[];rng=np.random.default_rng(42)
    for (year,pos,cohort),g in x.groupby(["season","position","cohort"]):
        p=g.pivot(index=KEY,columns="variant",values=["mae","crps"])
        h=g.loc[g.variant.eq("historical")]
        for loss in ("mae","crps"):
            diff=(p[loss].personnel-p[loss].historical).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(diff),size=(1000,len(diff)));boot=diff["sum"].to_numpy()[ix].sum(axis=1)/diff["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),position=pos,cohort=cohort,loss=loss,n=len(p),historical=float(p[loss].historical.mean()),personnel=float(p[loss].personnel.mean()),direct_mae=float(abs(h.direct-h.actual).mean()) if cohort=="direct" else None,delta_95=np.quantile(boot,[.025,.975]).tolist(),recorded_rate=float(h.recorded.mean())))
    x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"personnel_paths.parquet",index=False);a.to_csv(out/"allocation_audit.csv",index=False);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":rows,"limitations":["2025–26 chart-era only; no timestamped injury status. Named returning/new chart candidates not confirmed active; old players not forced out. Slot transport targets chart-adjusted expected shares but finite paths approximate them; historical path correlation partially retained.","Both arms resimulated with same execution and TD model definitions and seed; differing counts can alter RNG consumption, not exact common random numbers. Archived allocated team TD totals capped by new capacity; shortfalls explicit. Pass TD QB/receiver totals reconcile but not paired at play level.","Analytical regulation score adds scramble yards and interceptions, still omits scramble TD, fumbles, OT, other scoring. Evaluated vs official full PPR, direct cohort and new chart-only cohort separately. Same source scoring, repeated retrospective folds. No production promotion."]},indent=2)+"\n")
    print("PERSONNEL_JOINT_RESULTS",json.dumps(rows),flush=True)
    print("PERSONNEL_JOINT_CAPACITY",a.groupby(["season","variant"])[["unallocated_pass","unallocated_run"]].sum().reset_index().to_json(orient="records"),flush=True)
if __name__=="__main__":main()
