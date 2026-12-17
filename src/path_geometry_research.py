"""Constrain ordinary scrimmage boundary crossings and terminal TD geometry.
Matched Phase32 cohort, archived receiver marks, same engine RNG.
Research only: terminal bridges and nonoffensive score bundles remain empirical.
"""
from pathlib import Path
import json,time,hashlib,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from paired_yards_research import setup_rates
from path_actor_pilot import Observer,link,weighted_crps,N,STATS,IDX,CORE

def geometry_gate(base,td,fumble,terminal,y,field,own,opp):
    supported=np.isin(base,[0,1,4])
    scoring=td&supported
    ordinary=supported&~td&~fumble&(own==0)&(opp==0)
    return (~scoring|(terminal&(own>=6)))&(~ordinary|(np.isfinite(y)&(y<field)&(y>field-100)))

class GeometryObserver(Observer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.terminal=self.raw.terminal.to_numpy(bool)
        self.corrected=np.zeros((self.n,2),int)
        self.other_boundary=np.zeros((self.n,2),int)
        self.gate_rejections=0
    def feasible(self,q,side,k,field,own,opp,valid):
        good=geometry_gate(self.base[k],self.td[k],self.fumble[k],self.terminal[k],self.y[k],field,own,opp)
        self.gate_rejections+=int((valid&~good).sum())
        return good
    def accept(self,q,side,k,field,own,opp):
        for i in (0,1):
            mask=side==i
            if not mask.any():continue
            a=q[mask];j=k[mask];b=self.base[j];act=self.action[j];td=self.td[j];y=self.y[j];f=field[mask];points=own[mask]
            supported=td&np.isin(b,[0,1,4])
            self.corrected[a,i]+=supported&(y!=f)
            y=np.where(supported,f,y)
            self.other_boundary[a,i]+=(~td)&np.isin(b,[0,1,4])&np.isfinite(y)&((y>=f)|(y<=f-100))
            scr=act<2
            self.diag[a,i,0]+=scr&~np.isin(b,[0,1,2,3,4,5])
            self.diag[a,i,1]+=(np.isin(b,[2,5])&~self.target[j])
            self.diag[a,i,2]+=td&~np.isin(b,[0,1,4])
            self.diag[a,i,3]+=td&(points<6)
            self.diag[a,i,4]+=td&np.isin(b,[0,1,4])&np.isfinite(y)&(y!=f)
            self.diag[a,i,5]+=np.isin(b,[0,1,4])&~np.isfinite(y)
            self.diag[a,i,6]+=scr&self.fumble[j]
            for event in (0,1,2,4,5):
                for scoring in (False,True):
                    sel=(b==event)&(td==scoring)
                    if not sel.any():continue
                    path=a[sel];yard=np.nan_to_num(y[sel],nan=0.).astype(int)
                    if event in (0,4):
                        pid=self.choose(i,"rushing_tds" if scoring else "carries",len(path))
                        self.add(i,path,pid,"carries");self.add(i,path,pid,"rushing_yards",yard)
                        if scoring:self.add(i,path,pid,"rushing_tds")
                    elif event==1:
                        qb=self.choose(i,"passing_tds" if scoring else "completed_pass",len(path))
                        rec=self.choose(i,"receiving_tds" if scoring else "caught_target",len(path))
                        for f1,v in (("attempts",1),("completions",1),("passing_yards",yard)):self.add(i,path,qb,f1,v)
                        for f1,v in (("targets",1),("receptions",1),("receiving_yards",yard)):self.add(i,path,rec,f1,v)
                        if scoring:self.add(i,path,qb,"passing_tds");self.add(i,path,rec,"receiving_tds")
                    else:
                        qb=self.choose(i,"attempts",len(path));self.add(i,path,qb,"attempts")
                        if event==5:self.add(i,path,qb,"passing_interceptions")
                        hit=self.target[j[sel]]
                        if hit.any():
                            rec=self.choose(i,"targets",int(hit.sum()));self.add(i,path[hit],rec,"targets")
            # Kneels/spikes are separate archived actions. Credit their
            # observed mark to a passer-candidate, not a randomly chosen RB.
            for kind in (4,5):
                sel=act==kind
                if sel.any():
                    path=a[sel];qb=self.choose(i,"attempts",len(path))
                    if kind==4:
                        self.add(i,path,qb,"carries");self.add(i,path,qb,"rushing_yards",np.nan_to_num(y[sel],nan=0.).astype(int))
                    else:self.add(i,path,qb,"attempts")

    def finish(self,keep):
        super().finish(keep)
        self.corrected=self.corrected[keep];self.other_boundary=self.other_boundary[keep]
        if self.diag[:,:,4].any():raise ValueError("Supported TD geometry violated")
        if self.diag[:,:,3].any():raise ValueError("TD score contradiction")

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points):
    # 2 deterministic games/week; sample before any actual performance filter.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    g=g.sort_values("sample").groupby(["season","week"],sort=False).head(2)
    g["fold"]=((g.week-1)//4)*4+1
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    groups={k:team_setup(v) for k,v in a.groupby(["game_id","side"],sort=False)}
    rg={k:v for k,v in rates.groupby(["game_id","team"],sort=False)}
    # No full-game outcome comparison for OT; exact historical reg box
    # cohort derived from schedule's official overtime indicator.
    has_ot="overtime" in s.columns
    ot=s.set_index("game_id").overtime if has_ot else pd.Series(dtype=float)
    scoretruth=truth.set_index("game_id")
    # Phase27's core actual and core point forecast are scoring-only inputs.
    pp=ppr.loc[ppr.model.eq("component_core_only"),["game_id","team","player_id","prior_pos","active_prior","actual_core","pred"]]
    pg={k:v for k,v in pp.groupby(["game_id","team"],sort=False)}
    audits=[];grades=[];teams=[]
    for (yr,wk),q in g.groupby(["season","fold"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        train=p.loc[p.game_id.isin(ids)]
        o=opens.loc[opens.game_id.isin(ids),[f"{k}_{h}" for k in cols for h in (1,2)]].to_numpy(float).reshape(-1,len(cols),2)
        pool,vals=make_pool(train,clubs,"snap")
        donor=train.loc[~train.bridge_bad]
        if len(donor)!=len(vals):raise ValueError("Donor index alignment")
        for r in q.itertuples(index=False):
            m=[groups[(r.game_id,k)] for k in ("home","away")]
            rates2=[rg[(r.game_id,k)] for k in (r.home_team,r.away_team)]
            observer=GeometryObserver(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()))
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),
                **{k:int(v) for k,v in zip(["unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble"],diag)},
                team_paths=int(2*len(sc)),td_points_exceed_score=int(over),corrected_td_yards=int(observer.corrected.sum()),
                other_boundary=int(observer.other_boundary.sum()),gate_rejections=int(observer.gate_rejections),score_own_td_credit=int(td.sum()),**{k:v for k,v in di.items() if k!="paths"}))
            if not valid:continue
            w,cal=anchor_tilt(sc,[r.ph,r.pa])
            y=scoretruth.loc[r.game_id,["home_points","away_points"]].to_numpy(float)
            for side in (0,1):
                team=(r.home_team,r.away_team)[side]
                row=dict(game_id=r.game_id,season=int(yr),week=int(r.week),team=team,score_actual=float(y[side]),score_pred=float(w@sc[:,side]),ess=float(cal["ess"]))
                for k,j in IDX.items():row[k]=float(w@observer.team_stats[:,side,j])
                teams.append(row)
                if not has_ot or pd.isna(ot.get(r.game_id,np.nan)) or float(ot[r.game_id])!=0:continue
                if (r.game_id,team) not in pg:continue
                v=pg[(r.game_id,team)].copy()
                lookup={p:j for j,p in enumerate(observer.players[side])}
                if not v.player_id.isin(lookup).all():raise ValueError("PPR candidate mismatch")
                ix=v.player_id.map(lookup).to_numpy(int)
                path=observer.arr[side][:,ix]@CORE
                actual=v.actual_core.to_numpy(float);pred=w@path
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                       active=bool(z.active_prior),actual=float(actual[j]),pred=float(pred[j]),component=float(z.pred),
                       crps=float(weighted_crps(path[:,j:j+1],w,actual[j])[0])))
        print("GEOMETRY_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot


def compare(x,base):
    keys=["game_id","team","player_id"]
    b=base[keys+["actual","pred","crps"]].rename(columns={"actual":"old_actual","pred":"old_pred","crps":"old_crps"})
    j=x.merge(b,on=keys,validate="one_to_one")
    np.testing.assert_allclose(j.actual,j.old_actual)
    rows=[]
    for window,w in (("all_years",j),("2020_24",j.loc[j.season.between(2020,2024)]),("2025",j.loc[j.season.eq(2025)]),("2026",j.loc[j.season.eq(2026)])):
        for segment,g in (("all",w),("prior5",w.loc[w.active])):
            for role,z in [("ALL",g)]+list(g.groupby("position")):
                if z.empty:continue
                d=(z.pred-z.actual).abs()-(z.old_pred-z.actual).abs()
                c=z.assign(delta=d).groupby(["season","week"]).delta.agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                rows.append(dict(window=window,segment=segment,position=role,n=len(z),mae=float((z.pred-z.actual).abs().mean()),
                  old_mae=float((z.old_pred-z.actual).abs().mean()),component_mae=float((z.component-z.actual).abs().mean()),
                  bias=float((z.pred-z.actual).mean()),crps=float(z.crps.mean()),old_crps=float(z.old_crps.mean()),
                  delta=float(d.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows,len(j)

class Tests(unittest.TestCase):
    def test_gate(self):
        base=np.array([1,1,0,0,0,3])
        td=np.array([1,1,0,0,0,0],bool)
        good=geometry_gate(base,td,np.zeros(6,bool),np.array([1,0,0,1,0,0],bool),np.array([20,20,10,10,-91,0]),np.array([5,5,11,10,10,10]),np.array([7,7,0,0,0,0]),np.zeros(6))
        np.testing.assert_array_equal(good,[True,False,True,False,False,True])

def main():
    root=Path("reports");out=root/"path_geometry";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",old/"player_scores.parquet",old/"team_stats.parquet",old/"path_audit.csv"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,base,base_teams=[pd.read_parquet(f) for f in paths[3:13]]
    old_audit=pd.read_csv(paths[13]);s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    raw=raw.drop(columns="_merge")
    p=link(p,raw);p,d,o,truth,cols,source=bridge(p,d,s,pre)
    print("GEOMETRY_SOURCE",json.dumps(source),flush=True)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,has_ot=evaluate(p,d,o,truth,cols,s,a,rates,pp,points)
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"team_stats.parquet",index=False)
    rows,n=compare(x,base);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    j=v.merge(base_teams,on=["game_id","team"],suffixes=("","_old"),validate="one_to_one")
    np.testing.assert_allclose(j.score_actual,j.score_actual_old)
    scores=dict(team_games=len(j),score_mae=float((j.score_pred-j.score_actual).abs().mean()),
        old_score_mae=float((j.score_pred_old-j.score_actual).abs().mean()),mean_ess=float(j.ess.mean()))
    summary={k:int(c[k].sum()) for k in ("paths","team_paths","unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble","td_points_exceed_score","score_own_td_credit","corrected_td_yards","other_boundary","gate_rejections")}
    summary.update(games=len(c),matched=int(c.matched.sum()),old_paths=int(old_audit.paths.sum()),matched_player_rows=n,seconds=time.perf_counter()-tick)
    report=dict(source=source,audit=summary,score_comparison=scores,results=rows,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
       limitations=["Matched Phase32 deterministic 242-game sample, 256 attempts/game, pinned receiver marks, no fresh PBP fetch. Prior-only four-week frozen clock engine. Actor RNG unchanged, rejection gate changes accepted paths.",
        "Supported offensive TDs must be terminal and have at least six own points. Their credited yards equal current distance to goal; terminal state transition already uses empirical next-possession bridge. Ordinary rush/catch/scramble without TD/fumble/score cannot cross either goal line. Rejection counted; no forced termination. Other scoring, fumble and penalty geometry remains empirical and audited.",
        "Not a rules-complete engine: terminal field positions and scoring bundles may still transplant contextual donor effects, nonoffensive scores, unsupported TDs and fumbles not fully attributed. Compare core fantasy only on non-OT common rows; no full PPR, prospective holdout or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("GEOMETRY_AUDIT",json.dumps(summary),flush=True);print("GEOMETRY_SCORE",json.dumps(scores),flush=True)
    print("GEOMETRY_RESULTS",json.dumps(rows),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
