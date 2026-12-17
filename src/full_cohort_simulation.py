"""Full-cohort simulator validation against score and team-volume baselines.
4096 attempted joint regulation paths; compare coherent weighted scripts
to prior-only rolling averages. No target actuals used in forecasting.
"""
from pathlib import Path
import json,time,unittest,hashlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt,grade,scripts,MODEL,SCRIPT
from game_path_convergence import cdf_weights
from advanced_game_tournament import distribution,matched_summary
from final_score_research import ot_kernel,validate,FINAL
from long_game_benchmark import KEY,Y

N=4096
VOLUME=["blocks","snaps","dropbacks","rushes","huddles"]
def team_history(truth,s):
    g=truth.merge(s[["game_id","home_team","away_team","kickoff"]],on="game_id",validate="one_to_one")
    frames=[]
    for side,other in (("home","away"),("away","home")):
        a=g[["game_id","kickoff",side+"_team",other+"_team"]+[side+"_"+k for k in VOLUME]].copy()
        a=a.rename(columns={side+"_team":"team",other+"_team":"opponent",**{side+"_"+k:k for k in VOLUME}})
        frames.append(a)
    return pd.concat(frames,ignore_index=True).sort_values(["kickoff","game_id","team"])

def means(h,k):
    # Shrink sparse teams to the observed pooled mean, using 4 prior games'
    # equivalent mass; identical weighting of scrimmage totals preserves
    # snaps = dropbacks + rushes.
    league=h[VOLUME].mean().to_numpy(float)
    a=h.groupby(k,sort=False).tail(8).groupby(k)[VOLUME].agg(["sum","count"])
    return league,{name: (np.array([row[(v,"sum")] for v in VOLUME])+4*league)/(np.array([row[(v,"count")] for v in VOLUME])+4) for name,row in a.iterrows()}

def history_models(h):
    league,off=means(h,"team")
    _,de=means(h,"opponent")
    return league,off,de

def simple_script(r,models):
    league,off,de=models
    for label in ("league_volume","team_last8","matchup_last8"):
        row=dict(game_id=r.game_id,season=int(r.season),week=int(r.week),model=label)
        for side,other in (("home","away"),("away","home")):
            o=off.get(getattr(r,side+"_team"),league)
            d=de.get(getattr(r,other+"_team"),league)
            v=league if label=="league_volume" else o if label=="team_last8" else .5*(o+d)
            for k,x in zip(VOLUME,v):
                row[side+"_"+k+"_pred"]=float(x)
                row[side+"_"+k+"_actual"]=float(getattr(r,side+"_"+k))
        yield row

def evaluate(p,d,o,truth,panel,points,s,open_cols,out):
    g=points.loc[points.model.eq(MODEL)].merge(panel[["game_id"]+FINAL],on="game_id",validate="one_to_one")
    z=g.merge(truth.drop(columns=Y),on="game_id",validate="one_to_one")
    v=truth.merge(panel[["game_id"]+Y],on="game_id",suffixes=("_marks","_panel"),validate="one_to_one")
    for k in Y:
        if not v[k+"_marks"].eq(v[k+"_panel"]).all():raise ValueError("Regulation truth mismatch")
    hist=panel[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    hv=team_history(truth,s)
    z=z.loc[z.season.ge(2017)].copy()
    if len(z)!=2591:raise ValueError("Unexpected full-cohort coverage")
    z["refit_week"]=((z.week-1)//4)*4+1
    regs=[];finals=[];script=[];cov=[]
    for (yr,wk),q in z.groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future leakage")
        opens=o.loc[o.game_id.isin(ids),[f"{k}_{h}" for k in open_cols for h in (1,2)]].to_numpy(float).reshape(-1,len(open_cols),2)
        if not len(opens):raise ValueError("Missing opening states")
        snap,sa=make_pool(p.loc[p.game_id.isin(ids)],clubs,"snap")
        analog,da=make_pool(d.loc[d.game_id.isin(ids)],clubs,"drive")
        prior=g.loc[g.season.between(yr-3,yr-1)]
        if len(prior)<250:raise ValueError("Insufficient empirical history")
        models=history_models(hv.loc[hv.game_id.isin(ids)])
        rr=[];ff=[];ss=[];cc=[]
        for r in q.itertuples(index=False):
            emp,ew=distribution(r,prior,True)
            inc,pr=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
            draws=[]
            for label,kind,pool,a,adj in (("drive_team","drive",analog,da,1),("snap_league","snap",snap,sa,0),("snap_team","snap",snap,sa,1)):
                start=time.perf_counter();sc,h,t,diag=simulate(r,opens,pool,a,clubs,kind,adj,n=N)
                diag["seconds"]=time.perf_counter()-start
                cc.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=label,**diag))
                draws.append((label,sc,h,t,diag))
            matched=all(len(a[1])>=.95*N for a in draws)
            for c in cc[-3:]:c["matched"]=int(matched)
            if not matched:continue
            reg,final=grade(r,emp,ew,inc,pr,"empirical");rr.append(reg);ff.append(final)
            ss.extend(simple_script(r,models))
            for label,sc,h,t,diag in draws:
                raw=np.full(len(sc),1/len(sc))
                mw,md=anchor_tilt(sc,[r.ph,r.pa])
                cw,cd=cdf_weights(sc,emp,ew,.5)
                cd["anchor_error"]=float(np.linalg.norm(cw@sc-[r.ph,r.pa]))
                for suffix,w,info in (("_raw",raw,dict(ess=1.,damped=0,success=1,anchor_error=float(np.linalg.norm(raw@sc-[r.ph,r.pa])))),("_mean",mw,md),("_cdf",cw,cd)):
                    name=label+suffix
                    reg,final=grade(r,sc,w,inc,pr,name);rr.append(reg);ff.append(final)
                    ss.append(scripts(r,sc,h,t,w,name,{**diag,**info}))
        for name,buf,coll in (("reg",rr,regs),("final",ff,finals),("script",ss,script),("coverage",cc,cov)):
            f=pd.DataFrame(buf);coll.append(f);f.to_parquet(out/f"{name}_{yr}_{wk:02d}.parquet",index=False)
        print("FULL_COHORT_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q),matched=sum(x["matched"] for x in cc)//3,seconds=time.perf_counter()-tick)),flush=True)
    return tuple(pd.concat(v,ignore_index=True) for v in (regs,finals,script,cov))

def volume_summary(script):
    rows=[]
    for window,z in (("2017_24",script.loc[script.season.between(2017,2024)]),("2025",script.loc[script.season.eq(2025)]),("2026",script.loc[script.season.eq(2026)])):
        for k in VOLUME:
            pred=[s+"_"+k+"_pred" for s in ("home","away")]
            actual=[s+"_"+k+"_actual" for s in ("home","away")]
            base=z.loc[z.model.eq("matchup_last8")].set_index("game_id")
            for model,g in z.groupby("model"):
                g=g.set_index("game_id")
                if set(g.index)!=set(base.index):raise ValueError("Unmatched script evaluation")
                b=base.loc[g.index]
                err=g[pred].to_numpy()-g[actual].to_numpy()
                berr=b[pred].to_numpy()-b[actual].to_numpy()
                delta=np.abs(err).mean(axis=1)-np.abs(berr).mean(axis=1)
                v=pd.DataFrame({"delta":delta,"season":g.season.to_numpy(),"week":g.week.to_numpy()}).groupby(["season","week"])["delta"].agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(v),size=(1000,len(v)))
                ci=np.quantile(v["sum"].to_numpy()[ix].sum(axis=1)/v["size"].to_numpy()[ix].sum(axis=1),[.025,.975])
                rows.append(dict(window=window,model=model,metric=k,games=len(g),mae=float(np.abs(err).mean()),rmse=float(np.sqrt(np.square(err).mean())),bias=float(err.mean()),predicted=float(g[pred].to_numpy().mean()),actual=float(g[actual].to_numpy().mean()),delta=float(delta.mean()),delta95=ci.tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_volume(self):
        h=pd.DataFrame({"team":["A","B"],"opponent":["B","A"],"blocks":[10,11],"snaps":[60,70],"dropbacks":[40,45],"rushes":[20,25],"huddles":[2,3]})
        league,off,de=history_models(h)
        for a in [league,*off.values(),*de.values()]:self.assertAlmostEqual(a[1],a[2]+a[3])
    def test_script_summary(self):
        rows=[]
        for name,delta in (("matchup_last8",2),("snap_team_cdf",1)):
            row=dict(game_id="a",season=2026,week=1,model=name)
            for side in ("home","away"):
                for k in VOLUME:row[side+"_"+k+"_pred"]=10+delta;row[side+"_"+k+"_actual"]=10
            rows.append(row)
        v=volume_summary(pd.DataFrame(rows))
        self.assertTrue(all(x["delta"]==-1 for x in v if x["model"]=="snap_team_cdf"))

def main():
    root=Path("reports");out=root/"full_cohort_simulation";out.mkdir(parents=True,exist_ok=True)
    src=root/"drive_transition_research"
    files=[src/"joint_snap_transitions.parquet",src/"observed_drive_intervals.parquet",src/"prestart_scoring.csv",root/"feature_family_ablation/retrieved_schedule.parquet",root/"long_game_benchmark/panel.parquet",root/"recency_research/point_forecasts.parquet"]
    p,d=pd.read_parquet(files[0]),pd.read_parquet(files[1]);pre=pd.read_csv(files[2]);s,panel,points=[pd.read_parquet(f) for f in files[3:]]
    s["kickoff"]=kickoff_utc(s);validate(panel)
    p,d,o,truth,cols,audit=bridge(p,d,s,pre)
    reg,final,script,cov=evaluate(p,d,o,truth,panel,points,s,cols,out)
    for name,v in (("regulation_scores",reg),("final_scores",final),("scripts",script),("coverage",cov)):v.to_parquet(out/(name+".parquet"),index=False)
    rr=matched_summary(reg,"empirical");ff=matched_summary(final,"empirical");vv=volume_summary(script)
    cc=[dict(model=name,games=len(g),matched=int(g.matched.sum()),mean_paths=float(g.paths.mean()),invalid=float(g.invalid.mean()),seconds=float(g.seconds.sum())) for name,g in cov.groupby("model")]
    pd.DataFrame(vv).to_csv(out/"volume_comparisons.csv",index=False)
    report=dict(source=audit,regulation=rr,final=ff,volume=vv,coverage=cc,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
      limitations=["Full previously inspected 2591-game retrospective cohort, not independent prospective holdout. Fixed 4096 attempted paths; match >=95% completion across three engines.",
      "Prior-only four-week folds; three volume controls (league, last8 team shrunk with four league games, equal offense/defense mixture). Volume baselines predict means, not path distributions. Game-week cluster intervals, no multiplicity correction.",
      "Raw, pregame mean, and CDF(.5) path weighting for team drive, league snap, team snap. Empirical score comparator remains separate. Regulation play counts exclude kneels/spikes and OT; huddle count is observed no-huddle flag. Terminal/penalty/OT mechanics remain approximate. No player attribution or production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,v in (("REG",rr),("FINAL",ff),("VOLUME",vv),("COVERAGE",cc)):print("FULL_COHORT_"+k,json.dumps(v),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
