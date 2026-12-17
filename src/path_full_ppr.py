"""Full source-PPR evaluation on Phase34 role-uncertain regulation paths.

Lost-fumble actor is a modeled proxy, not a recovered fumbler identity.
Core actor RNG and football paths are unchanged. Prior-only residual for
unmodeled conversions, return scores and other scoring differences.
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
from path_actor_pilot import link,weighted_crps,N,IDX,CORE
from path_role_research import RoleObserver,weighted_bounds
from snapshot_loader import player_stats
from data_contract import normalize_teams

KEY=["game_id","team","player_id"]
FUMBLES=["sack_fumbles_lost","rushing_fumbles_lost","receiving_fumbles_lost"]
FIELDS=["passing_interceptions"]+FUMBLES

def attach_scoring(archive,fresh):
    fresh=normalize_teams(fresh)
    if "season_type" in fresh:fresh=fresh.loc[fresh.season_type.eq("REG")]
    fresh=fresh.loc[fresh.game_id.isin(archive.game_id)&fresh.player_id.notna()&fresh.player_id.astype("string").str.strip().ne("").fillna(False)].copy()
    fresh["player_id"]=fresh.player_id.astype(str)
    cols=KEY+FIELDS+["fantasy_points_ppr","attempts","carries","targets"]
    if not set(cols)<=set(fresh):raise ValueError("Missing turnover fields "+str(sorted(set(cols)-set(fresh))))
    z=archive.merge(fresh[cols],on=KEY,how="outer",validate="one_to_one",indicator=True,suffixes=("","_fresh"))
    if not z._merge.eq("both").all():raise ValueError("Scoring source keys revised")
    for k in ("fantasy_points_ppr","attempts","carries","targets"):
        np.testing.assert_allclose(z[k],z[k+"_fresh"],atol=1e-8)
    v=z[FIELDS].to_numpy(float)
    if not np.isfinite(v).all() or (v<0).any() or not np.allclose(v,np.rint(v)):raise ValueError("Invalid turnover counts")
    z["remaining"]=z.residual+2*z[FIELDS].sum(1)
    return z.drop(columns=["_merge"]+[k+"_fresh" for k in ("fantasy_points_ppr","attempts","carries","targets")])

def prior_remaining(box,s,yr,wk,team,players):
    ids=set(release_history(s,yr,wk))
    a=box.loc[box.game_id.isin(ids)&box.team.eq(team)].sort_values(["kickoff","game_id"])
    games=a.game_id.drop_duplicates().tolist()[-8:]
    if not games:return np.zeros(len(players))
    p=a.loc[a.game_id.isin(games)].pivot(index="player_id",columns="game_id",values="remaining").reindex(index=players,columns=games).fillna(0.)
    w=np.exp2(-np.arange(len(games)-1,-1,-1)/3)
    return p.to_numpy(float)@w/(w.sum()+4)

def point_panel(ppr):
    names={"component_core_only":"core_component","component":"component","blend75":"point_blend"}
    a=ppr.loc[ppr.model.eq("component_core_only"),KEY+["prior_pos","active_prior","actual","actual_core","out_flag"]].copy()
    b=ppr.loc[ppr.model.isin(names)].pivot(index=KEY,columns="model",values="pred").rename(columns=names).reset_index()
    z=a.merge(b,on=KEY,validate="one_to_one")
    if len(z)!=len(a) or z[list(names.values())].isna().any().any():raise ValueError("Missing point baseline")
    return z

class TurnoverObserver(RoleObserver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.lost=[np.zeros((self.n,len(p)),dtype=np.int32) for p in self.players]
        self.turnover_rng=np.random.default_rng(0x64E2 ^ int(self.rng.bit_generator.state["state"]["state"]%(2**32)))
    def credit_fumble(self,side,path,actor,donor):
        mask=self.fumble[donor]
        if mask.any():np.add.at(self.lost[side],(path[mask],actor[mask]),1)
    def sack_actor(self,side,path):
        ix,p=self.path_maps[side]["attempts"];row=p[path]
        c=np.cumsum(row,axis=1);u=self.turnover_rng.random(len(path))
        j=np.minimum((c<=u[:,None]).sum(1),len(ix)-1)
        bad=row[np.arange(len(j)),j]<=0
        if bad.any():j[bad]=np.argmax(row[bad],axis=1)
        return ix[j]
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
                        pid=self.choose_paths(i,("attempts" if event==4 and self.model=="path_scramble" else ("rushing_tds" if scoring else "carries")),path)
                        self.add(i,path,pid,"carries");self.add(i,path,pid,"rushing_yards",yard)
                        if scoring:self.add(i,path,pid,"rushing_tds")
                        self.credit_fumble(i,path,pid,j[sel])
                    elif event==1:
                        qb=self.choose_paths(i,"passing_tds" if scoring else "completed_pass",path)
                        rec=self.choose_paths(i,"receiving_tds" if scoring else "caught_target",path)
                        for f1,v in (("attempts",1),("completions",1),("passing_yards",yard)):self.add(i,path,qb,f1,v)
                        for f1,v in (("targets",1),("receptions",1),("receiving_yards",yard)):self.add(i,path,rec,f1,v)
                        if scoring:self.add(i,path,qb,"passing_tds");self.add(i,path,rec,"receiving_tds")
                        self.credit_fumble(i,path,rec,j[sel])
                    else:
                        qb=self.choose_paths(i,"attempts",path);self.add(i,path,qb,"attempts")
                        if event==5:self.add(i,path,qb,"passing_interceptions")
                        hit=self.target[j[sel]]
                        if hit.any():
                            rec=self.choose_paths(i,"targets",path[hit]);self.add(i,path[hit],rec,"targets")
            # Sack fumbles have no core actor credit. Use separate RNG so
            # all original actor draws and core predictions remain identical.
            sack=(b==3)&self.fumble[j]&(act==0)
            if sack.any():
                path=a[sack];qb=self.sack_actor(i,path)
                self.credit_fumble(i,path,qb,j[sack])
            # Kneels/spikes are separate archived actions. Credit their
            # observed mark to a passer-candidate, not a randomly chosen RB.
            for kind in (4,5):
                sel=act==kind
                if sel.any():
                    path=a[sel];qb=self.choose_paths(i,"attempts",path)
                    if kind==4:
                        self.add(i,path,qb,"carries");self.add(i,path,qb,"rushing_yards",np.nan_to_num(y[sel],nan=0.).astype(int))
                    else:self.add(i,path,qb,"attempts")
    def finish(self,keep):
        super().finish(keep)
        self.lost=[a[keep] for a in self.lost]
        for i,m in enumerate(self.m):
            if (self.lost[i].sum(1)>self.diag[:,i,6]).any():raise ValueError("Fumble credits exceed observed lost-fumble marks")
            bad=set().union(*(set(z.loc[z.out_flag,"player_id"]) for z in m.values()))
            for p in bad:
                if self.lost[i][:,self.players[i].index(p)].any():raise ValueError("OUT fumble credit")

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,box):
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
    pp=point_panel(ppr)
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
            observer=TurnoverObserver(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()),model="path_share")
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),
                **{k:int(v) for k,v in zip(["unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble"],diag)},
                team_paths=int(2*len(sc)),td_points_exceed_score=int(over),model="path_share",assigned_fumbles=int(sum(f.sum() for f in observer.lost)),unsupported_fumbles=int(observer.diag[:,:,6].sum()-sum(f.sum() for f in observer.lost)),corrected_td_yards=int(observer.corrected.sum()),
                other_boundary=int(observer.other_boundary.sum()),gate_rejections=int(observer.gate_rejections),score_own_td_credit=int(td.sum()),**{k:v for k,v in di.items() if k!="paths"}))
            if not valid:continue
            w,cal=anchor_tilt(sc,[r.ph,r.pa])
            y=scoretruth.loc[r.game_id,["home_points","away_points"]].to_numpy(float)
            for side in (0,1):
                team=(r.home_team,r.away_team)[side]
                counts=observer.arr[side][:,:,IDX["attempts"]]
                top=np.divide(counts.max(1),counts.sum(1),out=np.zeros(len(counts),float),where=counts.sum(1)>0)
                row=dict(game_id=r.game_id,season=int(yr),week=int(r.week),team=team,model="path_share",score_actual=float(y[side]),score_pred=float(w@sc[:,side]),ess=float(cal["ess"]),top_passer_share=float(w@top),mean_passer_count=float(w@(counts>0).sum(1)))
                for k,j in IDX.items():row[k]=float(w@observer.team_stats[:,side,j])
                teams.append(row)
                if not has_ot or pd.isna(ot.get(r.game_id,np.nan)) or float(ot[r.game_id])!=0:continue
                if (r.game_id,team) not in pg:continue
                v=pg[(r.game_id,team)].copy()
                lookup={p:j for j,p in enumerate(observer.players[side])}
                if not v.player_id.isin(lookup).all():raise ValueError("PPR candidate mismatch")
                ix=v.player_id.map(lookup).to_numpy(int)
                core=observer.arr[side][:,ix]@CORE
                ints=observer.arr[side][:,ix,IDX["passing_interceptions"]]
                lost=observer.lost[side][:,ix]
                rem=prior_remaining(box,s,r.season,r.week,team,v.player_id)
                rem=np.where(v.out_flag.to_numpy(bool),0.,rem)
                # compare historical residual-only correction, explicit
                # interceptions, and explicit turnovers + remaining residual.
                residual=v.component.to_numpy(float)-v.core_component.to_numpy(float)
                full=core-2.*ints-2.*lost+rem[None,:]
                variants={"core_plus_residual":core+residual[None,:],
                          "explicit_turnovers":full,
                          "blend50":.5*full+.5*v.component.to_numpy(float)[None,:],
                          "blend75":.75*full+.25*v.component.to_numpy(float)[None,:]}
                corepred=w@core
                for model,path in variants.items():
                    actual=v.actual.to_numpy(float);pred=w@path
                    lo,hi=weighted_bounds(path,w);crps=weighted_crps(path,w,actual)
                    for j,z in enumerate(v.itertuples(index=False)):
                        grades.append(dict(game_id=r.game_id,team=team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                          active=bool(z.active_prior),actual=float(actual[j]),pred=float(pred[j]),component=float(z.component),point_blend=float(z.point_blend),core_pred=float(corepred[j]),
                          pred_int=float(w@ints[:,j]),pred_lost=float(w@lost[:,j]),remaining=float(rem[j]),model=model,
                          crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j])))
        print("FULL_PPR_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot

def summarize(x):
    rows=[]
    for window,w in (("all",x),("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for segment,g in (("all",w),("prior5",w.loc[w.active])):
            for (model,role),z in pd.concat([g,g.assign(position="ALL")]).groupby(["model","position"]):
                d=(z.pred-z.actual).abs()-(z.component-z.actual).abs()
                c=z.assign(delta=d).groupby(["season","week"]).delta.agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                rows.append(dict(window=window,segment=segment,model=model,position=role,n=len(z),
                  mae=float((z.pred-z.actual).abs().mean()),component_mae=float((z.component-z.actual).abs().mean()),point_blend_mae=float((z.point_blend-z.actual).abs().mean()),
                  rmse=float(np.sqrt(((z.pred-z.actual)**2).mean())),crps=float(z.crps.mean()),bias=float((z.pred-z.actual).mean()),
                  coverage80=float(z.covered.mean()),width80=float((z.p90-z.p10).mean()),delta=float(d.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_turnover_credit(self):
        o=object.__new__(TurnoverObserver);o.fumble=np.array([True,False,True]);o.lost=[np.zeros((3,2),int)]
        o.credit_fumble(0,np.array([0,1,2]),np.array([1,1,0]),np.array([0,1,2]))
        np.testing.assert_array_equal(o.lost[0],[[0,1],[0,0],[1,0]])

def main():
    root=Path("reports");out=root/"path_full_ppr";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";role=root/"path_role_research"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",role/"player_path_share.parquet",role/"team_path_share.parquet",role/"audit_path_share.csv",root/"ppr_research/ppr_source.parquet"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,base,base_teams=[pd.read_parquet(f) for f in paths[3:13]]
    old_audit=pd.read_csv(paths[13]);box=pd.read_parquet(paths[14]);s["kickoff"]=kickoff_utc(s)
    box=attach_scoring(box,player_stats(sorted(box.season.unique().astype(int).tolist())).to_pandas())
    box[KEY+FIELDS+["remaining"]].to_parquet(out/"retrieved_scoring_marks.parquet",index=False)
    print("FULL_PPR_SOURCE",json.dumps(dict(rows=len(box),remaining_nonzero=int(box.remaining.abs().gt(1e-8).sum()),interceptions=int(box.passing_interceptions.sum()),lost_fumbles=int(box[FUMBLES].sum().sum()))),flush=True)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,_=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,box)
    j=c.merge(old_audit,on="game_id",suffixes=("","_old"),validate="one_to_one")
    if len(j)!=len(c) or len(j)!=len(old_audit):raise ValueError("Game coverage mismatch")
    for k in ("paths","matched","gate_rejections","td_geometry_mismatch","td_points_exceed_score"):
        np.testing.assert_array_equal(j[k],j[k+"_old"])
    z=v.merge(base_teams,on=["game_id","team"],suffixes=("","_old"),validate="one_to_one")
    if len(z)!=len(v) or len(z)!=len(base_teams):raise ValueError("Team coverage mismatch")
    for k in ["score_pred","score_actual","ess"]+list(IDX):
        np.testing.assert_allclose(z[k],z[k+"_old"],atol=1e-8)
    j=x.loc[x.model.eq("explicit_turnovers")].merge(base,on=KEY,suffixes=("","_old"),validate="one_to_one")
    if len(j)!=len(base):raise ValueError("Core replay coverage mismatch")
    np.testing.assert_allclose(j.core_pred,j.pred_old,atol=1e-8)
    rows=summarize(x)
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"team_stats.parquet",index=False);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    audit=dict(games=len(c),paths=int(c.paths.sum()),lost_fumble_marks=int(c.lost_fumble.sum()),assigned_fumbles=int(c.assigned_fumbles.sum()),unsupported_fumbles=int(c.unsupported_fumbles.sum()),seconds=time.perf_counter()-tick)
    report=dict(source=source,audit=audit,results=rows,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Identical Phase34 path_share core player predictions and team score/count means asserted; same 242-game sample, 256 attempted paths/game, regulation only. Source full PPR truth on non-OT matched rows.",
        "Lost-fumble proxy: credit simulated rusher on rush/scramble, receiver on completion, separately drawn passer on sack. Donor lost-fumble marks do not uniquely identify fumbler or possession; unsupported events unallocated and counted. No claim verified fumbler identity, multiple-fumble accounting or full score ledger.",
        "Fresh box source turnover counts reconciled to pinned PPR/usage fields, remaining residual = archived PPR minus core plus 2 times interceptions and lost fumbles. Prior team-game weighted shrinkage for other scoring, no target leakage. Residual may include return/bonus scoring and source conventions; not event-simulated.",
        "Blend50/75 shift full simulation toward component point anchor; blend narrows distribution, coverage must be tested. Reused cohort, no prospective holdout, no overtime or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("FULL_PPR_AUDIT",json.dumps(audit),flush=True)
    print("FULL_PPR_RESULTS",json.dumps([r for r in rows if r["segment"]=="prior5" and (r["position"]=="ALL" or r["window"]=="all")]),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
