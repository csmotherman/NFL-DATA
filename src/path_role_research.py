"""Path-level player usage uncertainty on fixed Phase33 geometry paths.
Pre-game shares remain prior only; no target-game lineup or stats used.
"""
from pathlib import Path
import hashlib,json,time,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from paired_yards_research import setup_rates
from path_actor_pilot import link,weighted_crps,N,IDX,CORE
from path_geometry_research import GeometryObserver,compare

MODELS=("fixed","path_share","path_scramble")
CONCENTRATION={"attempts":8.,"carries":8.,"targets":24.}
PARENT={"attempts":"attempts","passing_tds":"attempts","completed_pass":"attempts",
        "carries":"carries","rushing_tds":"carries","targets":"targets","receiving_tds":"targets","caught_target":"targets"}

def latent_shares(p,n,concentration,rng):
    p=np.asarray(p,float);ok=p>0
    if not np.isclose(p.sum(),1.) or not ok.any():raise ValueError("Invalid prior share")
    v=np.zeros((n,len(p)),float)
    v[:,ok]=rng.gamma(np.maximum(p[ok]*concentration,1e-8),1.,size=(n,int(ok.sum())))
    z=v.sum(1,keepdims=True)
    return np.where(z>1e-15,v/np.maximum(z,1e-15),p)

def conditional_shares(p,base,latent):
    # Common path-level usage multipliers for ordinary, successful and TD
    # events; preserve structural zero probabilities across all roles.
    multiplier=np.divide(latent,base[None,:],out=np.zeros_like(latent),where=base[None,:]>0)
    v=multiplier*p[None,:];z=v.sum(1,keepdims=True)
    return np.where(z>1e-15,v/np.maximum(z,1e-15),p)

def weighted_bounds(path,w):
    order=np.argsort(path,axis=0);v=np.take_along_axis(path,order,axis=0);cdf=np.cumsum(w[order],axis=0)
    def q(p):return v[np.minimum((cdf<p).sum(0),len(w)-1),np.arange(path.shape[1])]
    return q(.1),q(.9)

class RoleObserver(GeometryObserver):
    def __init__(self,donors,teams,rates,seed,n=N,model="fixed"):
        super().__init__(donors,teams,rates,seed,n)
        self.model=model;self.path_maps=[]
        rng=np.random.default_rng(seed^0xA5B81D3)
        for a in self.maps:
            latent={k:latent_shares(a[k][1],n,c,rng) for k,c in CONCENTRATION.items()}
            v={}
            for k,(ix,p) in a.items():
                parent=PARENT[k];ix0,base=a[parent]
                np.testing.assert_array_equal(ix,ix0)
                v[k]=(ix,conditional_shares(p,base,latent[parent]))
            self.path_maps.append(v)
    def choose_paths(self,side,k,path):
        if self.model=="fixed":return self.choose(side,k,len(path))
        ix,p=self.path_maps[side][k];row=p[path]
        c=np.cumsum(row,axis=1);u=self.rng.random(len(path))
        j=np.minimum((c<=u[:,None]).sum(1),len(ix)-1)
        # Guard roundoff at the end of sparse categorical rows.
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
                    elif event==1:
                        qb=self.choose_paths(i,"passing_tds" if scoring else "completed_pass",path)
                        rec=self.choose_paths(i,"receiving_tds" if scoring else "caught_target",path)
                        for f1,v in (("attempts",1),("completions",1),("passing_yards",yard)):self.add(i,path,qb,f1,v)
                        for f1,v in (("targets",1),("receptions",1),("receiving_yards",yard)):self.add(i,path,rec,f1,v)
                        if scoring:self.add(i,path,qb,"passing_tds");self.add(i,path,rec,"receiving_tds")
                    else:
                        qb=self.choose_paths(i,"attempts",path);self.add(i,path,qb,"attempts")
                        if event==5:self.add(i,path,qb,"passing_interceptions")
                        hit=self.target[j[sel]]
                        if hit.any():
                            rec=self.choose_paths(i,"targets",path[hit]);self.add(i,path[hit],rec,"targets")
            # Kneels/spikes are separate archived actions. Credit their
            # observed mark to a passer-candidate, not a randomly chosen RB.
            for kind in (4,5):
                sel=act==kind
                if sel.any():
                    path=a[sel];qb=self.choose_paths(i,"attempts",path)
                    if kind==4:
                        self.add(i,path,qb,"carries");self.add(i,path,qb,"rushing_yards",np.nan_to_num(y[sel],nan=0.).astype(int))
                    else:self.add(i,path,qb,"attempts")



def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,model):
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
            observer=RoleObserver(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()),model=model)
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),
                **{k:int(v) for k,v in zip(["unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble"],diag)},
                team_paths=int(2*len(sc)),td_points_exceed_score=int(over),model=model,corrected_td_yards=int(observer.corrected.sum()),
                other_boundary=int(observer.other_boundary.sum()),gate_rejections=int(observer.gate_rejections),score_own_td_credit=int(td.sum()),**{k:v for k,v in di.items() if k!="paths"}))
            if not valid:continue
            w,cal=anchor_tilt(sc,[r.ph,r.pa])
            y=scoretruth.loc[r.game_id,["home_points","away_points"]].to_numpy(float)
            for side in (0,1):
                team=(r.home_team,r.away_team)[side]
                counts=observer.arr[side][:,:,IDX["attempts"]]
                top=np.divide(counts.max(1),counts.sum(1),out=np.zeros(len(counts),float),where=counts.sum(1)>0)
                row=dict(game_id=r.game_id,season=int(yr),week=int(r.week),team=team,model=model,score_actual=float(y[side]),score_pred=float(w@sc[:,side]),ess=float(cal["ess"]),top_passer_share=float(w@top),mean_passer_count=float(w@(counts>0).sum(1)))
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
                lo,hi=weighted_bounds(path,w)
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                       active=bool(z.active_prior),actual=float(actual[j]),pred=float(pred[j]),component=float(z.pred),
                       crps=float(weighted_crps(path[:,j:j+1],w,actual[j])[0]),model=model,p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j])))
        print("ROLE_PATH_FOLD",json.dumps(dict(model=model,season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot

class Tests(unittest.TestCase):
    def test_latent(self):
        p=np.array([.8,.2,0.]);v=latent_shares(p,10000,8.,np.random.default_rng(5))
        np.testing.assert_allclose(v.sum(1),1.);self.assertTrue((v[:,2]==0).all())
        np.testing.assert_allclose(v.mean(0),p,atol=.01)
        w=conditional_shares(np.array([.6,.4,0.]),p,v)
        np.testing.assert_allclose(w.sum(1),1.);self.assertTrue((w[:,2]==0).all())
    def test_bounds(self):
        a,b=weighted_bounds(np.array([[0.,3.],[2.,1.],[5.,4.]]),np.array([.2,.6,.2]))
        np.testing.assert_array_equal(a,[0,1]);np.testing.assert_array_equal(b,[5,4])

def main():
    root=Path("reports");out=root/"path_role_research";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";geo=root/"path_geometry"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",geo/"player_scores.parquet",geo/"team_stats.parquet",geo/"path_audit.csv"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,base,base_teams=[pd.read_parquet(f) for f in paths[3:13]]
    old_audit=pd.read_csv(paths[13]);s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    print("ROLE_PATH_SOURCE",json.dumps(source),flush=True)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    results=[];audits=[];players=[];teams=[]
    for model in MODELS:
        c,x,v,_=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,model)
        # Compare exactly matched player and team rows to Phase33; role
        # changes cannot affect the engine's score, clock, or coverage.
        j=c.merge(old_audit,on="game_id",suffixes=("","_old"),validate="one_to_one")
        if len(j)!=len(c) or len(j)!=len(old_audit):raise ValueError("Game coverage mismatch")
        for k in ("paths","matched","gate_rejections","td_geometry_mismatch","td_points_exceed_score"):
            np.testing.assert_array_equal(j[k],j[k+"_old"])
        z=v.merge(base_teams,on=["game_id","team"],suffixes=("","_old"),validate="one_to_one")
        if len(z)!=len(v) or len(z)!=len(base_teams):raise ValueError("Team coverage mismatch")
        for k in ["score_pred","score_actual","ess"]+list(IDX):
            np.testing.assert_allclose(z[k],z[k+"_old"],atol=1e-8)
        rows,n=compare(x,base)
        if n!=len(base) or n!=len(x):raise ValueError("Player coverage mismatch")
        if model=="fixed":
            zz=x.merge(base,on=["game_id","team","player_id"],suffixes=("","_old"),validate="one_to_one")
            np.testing.assert_allclose(zz.pred,zz.pred_old,atol=1e-8)
            np.testing.assert_allclose(zz.crps,zz.crps_old,atol=1e-8)
        for row in rows:
            row["model"]=model
            g=x
            if row["window"]=="2020_24":g=g.loc[g.season.between(2020,2024)]
            elif row["window"] in ("2025","2026"):g=g.loc[g.season.eq(int(row["window"]))]
            if row["segment"]=="prior5":g=g.loc[g.active]
            if row["position"]!="ALL":g=g.loc[g.position.eq(row["position"])]
            row.update(coverage80=float(g.covered.mean()),width80=float((g.p90-g.p10).mean()))
        results.extend(rows);audits.append(c);players.append(x);teams.append(v)
        print("ROLE_PATH_MODEL",json.dumps(dict(model=model,games=len(c),paths=int(c.paths.sum()),top_passer_share=float(v.top_passer_share.mean()),passers=float(v.mean_passer_count.mean()))),flush=True)
        x.to_parquet(out/f"player_{model}.parquet",index=False);v.to_parquet(out/f"team_{model}.parquet",index=False);c.to_csv(out/f"audit_{model}.csv",index=False)
    pd.DataFrame(results).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=source,results=results,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Same 242-game Phase33 cohort, 256 attempted regulation paths/game, score and all team stat means asserted identical. Fixed actor baseline exactly reproduces Phase33 player predictions.",
        "Path-level Dirichlet usage shares with fixed concentrations 8 for pass attempts/carries and 24 for targets from Phase30; conditional TD and completion roles share same multipliers. These are exploratory latent usage priors, not a verified starter/bench/depth-chart process.",
        "Scramble variant draws actor from passer shares for QB scrambles instead of total carry shares; box carry shares already include scrambles so potential double counting QB opportunities. Compare rather than assume improvement.",
        "Core fantasy only explicit non-OT games, no turnover/bonus scoring completion, no full PPR, no independent holdout, no production change. Other scoring/penalty geometry defects remain as in Phase33."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("ROLE_PATH_RESULTS",json.dumps([r for r in results if r["segment"]=="prior5" or r["position"]=="ALL"]),flush=True)
    print("ROLE_PATH_RUNTIME",json.dumps({"seconds":report["seconds"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
