"""Point-in-time skill-player availability and workload redistribution.

Separate injury-report (2020–24) and timestamped depth-chart (2025–26)
experiments. No actual game usage determines forecast candidates. OUT reports
are not confirmed inactive lists; depth-chart membership is not availability.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams,kickoff_utc
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from qb_availability_research import prepare_injuries
from injury_workload_research import known_out
from player_opportunity_research import UNKNOWN

OTHER="__OTHER__"
ROLES=("identified_targets","designed_rushes")
POSITIONS=("QB","RB","WR","TE")
POSITION_MAP={"QB":"QB","RB":"RB","HB":"RB","FB":"RB","WR":"WR","TE":"TE","LWR":"WR","RWR":"WR","SWR":"WR","XWR":"WR","ZWR":"WR","SLWR":"WR"}
EPS=.001

def prepare_chart(raw):
    required={"team","dt","pos_rank","pos_abb","gsis_id"}
    if required-set(raw):raise ValueError("No timestamped chart schema: "+str(sorted(required-set(raw))))
    d=normalize_teams(raw)
    d["dt"]=pd.to_datetime(d.dt,utc=True,errors="coerce",format="mixed")
    d["rank"]=pd.to_numeric(d.pos_rank,errors="coerce")
    d["position"]=d.pos_abb.astype("string").str.upper().map(POSITION_MAP)
    return d.loc[d.dt.notna()&d.gsis_id.notna()&d["rank"].ge(1)].copy()

def chart_at(d,team,cutoff):
    if pd.isna(cutoff):return {},"missing_kickoff"
    z=d.loc[d.team.eq(team)&d.dt.le(cutoff)]
    if z.empty:return {},"no_chart"
    dt=z.dt.max()
    if cutoff-dt>pd.Timedelta(days=7):return {},"stale"
    z=z.loc[z.dt.eq(dt)&z.position.notna()]
    out={}
    for pid,g in z.groupby("gsis_id"):
        if g.position.nunique()!=1:continue
        out[str(pid)]=(str(g.position.iloc[0]),int(g["rank"].min()))
    return out,"ok" if out else "no_skill_positions"

def prior(g,season,week,day):
    return g.loc[g.gameday.lt(day)&g.season.ge(season-1)&((g.season<season)|(g.season.eq(season)&g.week.lt(week)))]

def norm(x):
    x=np.asarray(x,float)
    if not np.isfinite(x).all() or (x<0).any() or x.sum()<=0:raise ValueError("Invalid workload mass")
    return x/x.sum()

def base_distribution(h3,old,ids):
    # Keep historical support and 5% OTHER. Tiny common mass for new chart
    # candidates keeps log loss finite without favoring the expansion model.
    c=h3.reindex(old,fill_value=0).to_numpy(float)+.5
    d=dict(zip(old,.95*norm(c)))
    d[OTHER]=.05
    q=np.array([d.get(pid,EPS) for pid in ids])
    return norm(q)

def remove_out(p,removed):
    q=p.copy();q[removed]*=EPS
    return norm(q)

def same_position(p,removed,positions,within=.7):
    # Reserve a fixed portion of removed mass for available teammates at the
    # same position; if no plausible teammate, revert to global proportions.
    q=p.copy();lost=q[removed]*(1-EPS);q[removed]*=EPS
    allowed=~removed;global_weights=norm(p*allowed)
    for i,m in zip(np.flatnonzero(removed),lost):
        eligible=allowed&(positions==positions[i])&np.isin(positions,POSITIONS)
        weight=p*eligible
        share=within if weight.sum()>0 else 0.
        q+=m*((1-share)*global_weights+(share*norm(weight) if share else 0.))
    return norm(q)

def chart_adjust(p,ids,chart,positions,h,old,removed):
    # Recover older per-appearance workloads for named chart candidates.
    # No chart absence penalty: charts do not enumerate all active players.
    q=p.copy()
    n_games=max(1,h.game_id.nunique())
    totals=h.groupby("actor_id").opportunities.sum()
    appearances=h.groupby("actor_id").game_id.nunique()
    team_mean=max(1.,float(h.opportunities.sum()/n_games))
    for j,pid in enumerate(ids):
        if pid not in chart or removed[j]:continue
        pos,rank=chart[pid]
        if rank>2:continue
        n=int(appearances.get(pid,0))
        if n<2:continue
        per_game=float(totals[pid]/n/team_mean)
        # Strong shrinkage; prevent the return signal from dominating history.
        strength=.5*n/(n+4)
        q[j]=max(q[j],(1-strength)*q[j]+strength*min(.8,per_game))
    return remove_out(norm(q),removed)

def role_prior(p,ids,chart,removed,rank_hist,pop):
    # Empirical chart rank shares from earlier games ONLY, including players
    # with zero usage. No observed test-game rank participation is consulted.
    q=np.zeros(len(ids),float)
    if len(rank_hist)<100 or not chart:return p
    for i,pid in enumerate(ids):
        if pid not in chart or removed[i]:continue
        pos,rank=chart[pid]
        z=rank_hist.loc[rank_hist.population.eq(pop)&rank_hist.position.eq(pos)&rank_hist["rank"].eq(min(rank,4))]
        if len(z)>=20:q[i]=float(z.share.mean())
    if q.sum()<=0:return p
    # Chart priors can name new players but never force unlisted players out.
    return remove_out(norm(.7*p+.3*norm(q)),removed)

def evaluate(ledger,stats,schedule,inj,charts):
    s=schedule.copy();s["kickoff"]=kickoff_utc(s);s["gameday"]=pd.to_datetime(s.gameday)
    teams=pd.concat([s.rename(columns={"home_team":"team","away_team":"opponent_team"}),s.rename(columns={"away_team":"team","home_team":"opponent_team"})],ignore_index=True)[["game_id","team","opponent_team","season","week","gameday","kickoff"]]
    if teams.duplicated(["game_id","team"]).any():raise ValueError("Duplicate team game")
    z=ledger.loc[ledger.population.isin(ROLES)].merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one")
    stats=stats.merge(s[["game_id","gameday","season","week"]],on="game_id",validate="many_to_one")
    by_game={(gid,team,pop):v for (gid,team,pop),v in z.groupby(["game_id","team","population"],sort=False)}
    rows=[];players=[];events=[];rank_rows=[];audits=[]
    for (year,week),g in teams.groupby(["season","week"],sort=True):
        cut=g.gameday.min();hist=prior(teams,year,week,cut)
        poshist=prior(stats,year,week,cut).sort_values(["gameday","game_id"])
        posmap=poshist.loc[poshist.position.isin(POSITIONS)].drop_duplicates("player_id",keep="last").set_index("player_id").position.astype(str).to_dict()
        rh=pd.DataFrame(rank_rows,columns=["game_id","season","week","gameday","population","position","rank","share"])
        if len(rh):rh=prior(rh,year,week,cut)
        for r in g.itertuples(index=False):
            prev=hist.loc[hist.team.eq(r.team)].sort_values(["gameday","game_id"]).tail(16)
            if len(prev)<3:continue
            cutoff=r.kickoff-pd.Timedelta(hours=1)
            supported=year in inj
            # Missing timestamped source is explicitly unknown.
            out=known_out(inj[year],r.team,week,cutoff) if supported else set()
            chart,chart_status=chart_at(charts[year],r.team,cutoff) if year in charts else ({},"schema_unavailable")
            audits.append(dict(season=int(year),game_id=r.game_id,team=r.team,injury_source=supported,known_out=len(out),chart_status=chart_status,chart_players=len(chart)))
            for pop in ROLES:
                cur=by_game.get((r.game_id,r.team,pop))
                if cur is None:continue
                frames=[by_game.get((gid,r.team,pop)) for gid in prev.game_id]
                frames=[v for v in frames if v is not None]
                if len(frames)<3:continue
                h=pd.concat(frames,ignore_index=True)
                h8=h.loc[h.game_id.isin(prev.tail(8).game_id)]
                h3=h.loc[h.game_id.isin(prev.tail(3).game_id)]
                if h8.empty:continue
                old=sorted(set(h8.actor_id.astype(str))|{UNKNOWN})
                eligible={pid for pid,(pos,rank) in chart.items() if pos in (("RB","WR","TE") if pop=="identified_targets" else POSITIONS)}
                ids=sorted((set(old)|eligible)-{OTHER})+[OTHER]
                positions=np.array([chart[pid][0] if pid in chart else posmap.get(pid,"UNKNOWN") for pid in ids])
                removed=np.array([pid in out and pid not in (OTHER,UNKNOWN) for pid in ids])
                b=base_distribution(h3.groupby("actor_id").opportunities.sum(),old,ids)
                simple=remove_out(b,removed);same=same_position(b,removed,positions)
                return_q=chart_adjust(simple,ids,chart,positions,h,old,removed)
                rank_q=role_prior(return_q,ids,chart,removed,rh,pop)
                actual=cur.groupby("actor_id").opportunities.sum()
                n=float(actual.sum());y=actual.reindex(ids,fill_value=0).to_numpy(float);y[-1]+=float(actual.loc[~actual.index.isin(ids)].sum());y=norm(y)
                out_mass=float(b[removed].sum())
                new=np.array([pid not in old and pid!=OTHER for pid in ids])
                returning=np.array([pid in eligible and pid not in set(h3.actor_id) and pid not in (OTHER,UNKNOWN) for pid in ids])
                # Label cohorts only from pregame inputs. Outcomes are scored later.
                for name,q in (("history",b),("out_proportional",simple),("out_position",same),("chart_return",return_q),("chart_rank",rank_q)):
                    rows.append(dict(season=int(year),week=int(week),game_id=r.game_id,team=r.team,population=pop,variant=name,
                        injury_source=supported,chart_covered=bool(chart),out_mass=out_mass,return_candidates=int(returning.sum()),actual_new_share=float(y[new].sum()),
                        other_share=float(y[-1]),tv=float(.5*abs(q-y).sum()),log_loss=float(-(y*np.log(np.maximum(q,1e-12))).sum()),
                        count_l1_half=float(.5*n*abs(q-y).sum()),return_actual_share=float(y[returning].sum()),return_pred_share=float(q[returning].sum())))
                    for j,pid in enumerate(ids):
                        if removed[j] or returning[j] or (pid not in old and pid!=OTHER):
                            players.append(dict(season=int(year),week=int(week),game_id=r.game_id,team=r.team,population=pop,variant=name,actor_id=pid,position=str(positions[j]),known_out=bool(removed[j]),return_candidate=bool(returning[j]),new_candidate=bool(new[j]),actual_share=float(y[j]),pred_share=float(q[j])))
                if out_mass>=.10 and supported:
                    # Observed share changes vs pregame history; descriptive,
                    # not causal, and not normalized by the actual game total
                    # until scoring the realized share.
                    for pos in (*POSITIONS,"UNKNOWN"):
                        mask=positions==pos if pos!="UNKNOWN" else ~np.isin(positions,POSITIONS)
                        surviving=mask&~removed
                        events.append(dict(season=int(year),game_id=r.game_id,team=r.team,population=pop,position=pos,removed_share=float(b[mask&removed].sum()),survivor_baseline=float(b[surviving].sum()),survivor_actual=float(y[surviving].sum()),delta=float((y-b)[surviving].sum()),team_volume_actual=n,team_volume_baseline=float(h3.opportunities.sum()/3)))
                # Rank history recorded only after prediction; strictly earlier
                # week/date filter when used. No current-week outcomes in fit.
                for pid,(pos,rank) in chart.items():
                    if pid in eligible:
                        rank_rows.append(dict(game_id=r.game_id,season=int(year),week=int(week),gameday=r.gameday,population=pop,position=pos,rank=min(rank,4),share=float(actual.get(pid,0)/n)))
        print("PERSONNEL_WEEK",int(year),int(week),len(g),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(players),pd.DataFrame(events),pd.DataFrame(audits)

def summarize(x):
    rng=np.random.default_rng(42);out=[]
    for (year,pop),g in x.groupby(["season","population"]):
        for name,a in (("all",g),("known_out_10",g.loc[g.injury_source&g.out_mass.ge(.10)]),("chart_covered",g.loc[g.chart_covered]),("chart_return",g.loc[g.chart_covered&g.return_candidates.gt(0)])):
            if a.empty:continue
            for loss in ("tv","log_loss","count_l1_half"):
                p=a.pivot(index=["game_id","team"],columns="variant",values=loss)
                if p.isna().any().any():raise ValueError("Unmatched variants")
                for v in p:
                    d=(p[v]-p.history).groupby(level="game_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)))
                    boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    out.append(dict(season=int(year),population=pop,group=name,loss=loss,variant=v,n=len(p),history=float(p.history.mean()),error=float(p[v].mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));root=Path("reports/personnel_redistribution");root.mkdir(parents=True,exist_ok=True)
    led=[];st=[];ss=[];inj={};charts={};coverage=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        ss.append(s)
        led.append(pd.read_parquet(f"reports/player_opportunities/opportunities_{year}.parquet"))
        p=normalize_teams(nfl.load_player_stats([year],summary_level="week").to_pandas())
        p=p.loc[p.game_id.isin(s.game_id)&p.player_id.notna(),["game_id","player_id","position"]].drop_duplicates()
        st.append(p)
        info={"season":year}
        try:
            i=prepare_injuries(nfl.load_injuries([year]).to_pandas())
            if len(i):inj[year]=i
            info["timestamped_injury_rows"]=len(i)
        except Exception as e:info["injury_error"]=str(e)[:200]
        try:
            raw=nfl.load_depth_charts([year]).to_pandas()
            d=prepare_chart(raw)
            if len(d):charts[year]=d
            info["timestamped_chart_rows"]=len(d);info["chart_position_values"]=d.pos_abb.value_counts().to_dict()
        except Exception as e:info["chart_error"]=str(e)[:200]
        coverage.append(info);print("PERSONNEL_SOURCE",json.dumps(info),flush=True)
    x,p,e,audit=evaluate(pd.concat(led,ignore_index=True),pd.concat(st,ignore_index=True),pd.concat(ss,ignore_index=True),inj,charts)
    r=summarize(x)
    x.to_parquet(root/"losses.parquet",index=False);p.to_parquet(root/"player_adjustments.parquet",index=False);e.to_csv(root/"injury_events.csv",index=False);audit.to_csv(root/"coverage.csv",index=False);pd.DataFrame(r).to_csv(root/"comparisons.csv",index=False)
    if len(e):
        effects=e.groupby(["season","population","position"]).agg(n=("game_id","size"),removed=("removed_share","mean"),delta=("delta","mean"),actual_volume=("team_volume_actual","mean"),prior_volume=("team_volume_baseline","mean")).reset_index().to_dict("records")
    else:effects=[]
    (root/"report.json").write_text(json.dumps({"coverage":coverage,"results":r,"effects":effects,"limitations":["Whole-game analytical targets and designed runs, not official box scores. Actual volume used only to score share allocation, not forecast game volume.","Known OUT is latest unambiguous timestamp-qualified report, not confirmed inactive. Chart membership does not establish active status; absent chart members are not forced out. Injury and chart coverage differ by year. Retained source revisions may be incomplete.","Same-position redistribution fixed 70%; chart return blend and rank pool weights fixed exploratory. Position classifications from earlier stats or pregame chart only. Returning candidate means chart listed without opportunities in prior three team games, not necessarily injury return. Prior team history misses some traded players and rookies.","Rank distributions learned from prior weeks and dates. Same support across variants; unlisted actors pooled OTHER. Descriptive observed share changes not causal. Game bootstrap ignores serial correlation/multiple tests. No production promotion."]},indent=2)+"\n")
    print("PERSONNEL_RESULTS",json.dumps([v for v in r if v["season"]>=2024 and v["group"]!="all" and v["loss"]=="tv"]),flush=True)
    print("PERSONNEL_EFFECTS",json.dumps([v for v in effects if v["season"]>=2023]),flush=True)
if __name__=="__main__":main()
