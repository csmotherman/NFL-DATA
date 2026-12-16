"""Regularized conditional team policy. Matched four-week frozen walk-forward.
Prior observed actions only. Discrete yard/tempo probabilities lifted to exact
integer support from training-only within-bin histograms. Research, not simulation.
"""
from pathlib import Path
import hashlib,json,time,unittest,warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from team_play_policy_research import BASIC,STATE,URGENCY,empirical,shrink,release_history,summarize
from chronology_audit import kickoff_utc

TASKS={
 "call":("action",0,5,None,[]),
 "no_huddle":("no_huddle_obs",0,1,None,[]),
 "yards":("yards",-99,99,[-10,-4,-1,0,1,3,5,8,12,20,35],["action"]),
 "tempo":("tempo",0,900,[1,5,10,15,20,25,30,35,40,45,60],["action","tempo_event"])}
# Base and team feature penalties are explicit candidates; no hand-set team rates.
LINEAR=[("linear_league","none",0.,False),("linear_team_main","main",.35,False),
 ("linear_team_state_strong","context",.15,False),("linear_team_state","context",.35,False),
 ("linear_matchup_state","matchup",.35,False),
 ("linear_league_recent","none",0.,True),("linear_matchup_recent","matchup",.35,True)]
def query_features(p,task):
    # Only pre-snap state for play call/no-huddle. Conditional outcomes receive
    # their already-generated action/event; never observed future outcomes.
    c=pd.DataFrame(index=p.index)
    for k in STATE:c[k]=p[k].astype(int).astype(str)
    extra=TASKS[task][4]
    for k in extra:c[k]=p[k].astype(int).astype(str)
    interactions=[("down","distance"),("down","zone"),("down","time_state"),
        ("down","score_state"),("half","score_state","time_state"),("zone","distance"),
        ("half","time_state","down"),("score_state","time_state","down")]
    if extra:
        interactions += [(k,"down"),(k,"distance"),(k,"zone"),(k,"half","time_state"),(k,"score_state","time_state")] if (k:=extra[0]) else []
        if len(extra)>1:interactions += [(extra[1],"time_state"),(extra[1],"score_state"),(extra[1],"half")]
    def cross(ks):
        v=c[ks[0]]
        for k in ks[1:]:v=v+"|"+c[k]
        return v
    for ks in interactions:c["x:"+"+".join(ks)]=cross(ks)
    base=c.copy()
    # Continuous hinge/spline-like basis, with fixed football-scale knots,
    # no learned transforms from evaluation data.
    nums=[]
    for k,knots,scale in [("ydstogo",[2,5,10,15,20],10),("yardline_100",[10,20,50,80],50),
                          ("score_differential",[-21,-14,-7,-3,0,3,7,14,21],14),
                          ("half_seconds_remaining",[120,300,600,900,1500],900)]:
        v=p[k].to_numpy(float)/scale
        nums.append(v)
        for knot in knots:nums.append(np.maximum(v-knot/scale,0))
    margin=p.score_differential.to_numpy(float)/14.
    urgency=1-np.clip(p.half_seconds_remaining.to_numpy(float)/1800.,0,1)
    second=p.half.eq(2).to_numpy(float)
    nums += [margin*urgency,margin*urgency*second,urgency*second]
    numeric=np.column_stack(nums)
    team_main=pd.DataFrame({"off":p.team.astype(str)},index=p.index)
    team_context=team_main.copy()
    matchup=team_context.copy()
    for side,col,frame in [("off","team",team_context),("def","opponent_team",matchup)]:
        t=p[col].astype(str)
        frame[side]=t
        for ks in [("down",),("distance",),("zone",),("half","score_state"),("half","time_state"),
                   ("half","score_state","time_state")]+[(k,) for k in extra]:
            frame[side+":"+"+".join(ks)]=t+"|"+cross(ks)
    matchup=pd.concat([team_context,matchup.drop(columns=["off"])],axis=1)
    return base,numeric,{"main":team_main,"context":team_context,"matchup":matchup}

def encode(h,q,task):
    a,x,teams=query_features(h,task);b,y,testteams=query_features(q,task)
    enc=OneHotEncoder(handle_unknown="ignore",sparse_output=True,dtype=np.float64)
    x=sparse.hstack([enc.fit_transform(a),sparse.csr_matrix(x)],format="csr")
    y=sparse.hstack([enc.transform(b),sparse.csr_matrix(y)],format="csr")
    t={}
    for k in teams:
        e=OneHotEncoder(handle_unknown="ignore",sparse_output=True,dtype=np.float64)
        t[k]=(e.fit_transform(teams[k]),e.transform(testteams[k]))
    return x,y,t

def target_classes(values,low,high,edges):
    grid=np.arange(low,high+1)
    mapping=np.arange(len(grid)) if edges is None else np.digitize(grid,edges)
    v=np.asarray(values,int)
    if (v<low).any() or (v>high).any():raise ValueError("Outside target support")
    return mapping[v-low],mapping

def lift(h,q,target,low,high,mapping,extra):
    """Within-class integer shape from training only; broad empirical fallback."""
    grid=np.arange(low,high+1)
    root=empirical(h,q,[],target,low,high)+.001
    if extra:
        raw=empirical(h,q,extra,target,low,high)
        root=raw+50*root/root.sum(axis=1,keepdims=True)
    result=np.zeros_like(root)
    for k in np.unique(mapping):
        mask=mapping==k
        v=root[:,mask]
        result[:,mask]=v/v.sum(axis=1,keepdims=True)
    return result

def probability_expand(pred,classes,n):
    out=np.zeros((len(pred),n))
    out[:,np.asarray(classes,int)]=pred
    # Small smoothing equally applied to all fitted variants.
    return (out+.000001)/(1+.000001*n)

def recent_weight(h,year,week):
    # Calendar of nominal football weeks; 8-week half-life, including a
    # finite offseason transition. Compared with equally weighted controls.
    age=(year-h.season.to_numpy())*22+week-h.week.to_numpy()
    if (age<=0).any():raise ValueError("Nonprior training week")
    w=np.power(.5,age/8)
    return w/w.mean()

def league_hist(h,q,target,low,high,extra):
    root=empirical(h,q,[],target,low,high)+.001
    root/=root.sum(axis=1,keepdims=True)
    b=shrink(empirical(h,q,BASIC+extra,target,low,high),root)
    return shrink(empirical(h,q,STATE+extra,target,low,high),b)

def tree_features(h,q,task,team):
    cols=["down","ydstogo","yardline_100","score_differential","half_seconds_remaining","qtr"]+TASKS[task][4]
    a=h[cols].to_numpy(float);b=q[cols].to_numpy(float)
    cat=[False]*len(cols)
    if team:
        for name in ("team","opponent_team"):
            mapping={v:i for i,v in enumerate(sorted(h[name].unique()))}
            a=np.column_stack([a,h[name].map(mapping).fillna(-1).to_numpy()])
            b=np.column_stack([b,q[name].map(mapping).fillna(-1).to_numpy()])
            cat.append(True)
    return a,b,cat

def record(q,p,target,low,high,task,name):
    vals=q[target].to_numpy(int)-low
    if p.shape!=(len(q),high-low+1) or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1):raise ValueError("Invalid probability shape")
    actual=p[np.arange(len(q)),vals]
    r=q[["game_id","season","week"]].copy();r["model"]=name;r["task"]=task
    if task in ("call","no_huddle"):
        r["loss"]=-np.log(np.maximum(actual,1e-12));r["secondary"]=np.square(p).sum(axis=1)-2*actual+1
        r["correct"]=(p.argmax(axis=1)==vals).astype(float)
    else:
        grid=np.arange(low,high+1)
        r["loss"]=np.square(np.cumsum(p,axis=1)-(grid[None,:]>=q[target].to_numpy()[:,None])).sum(axis=1)
        r["secondary"]=np.abs(p@grid-q[target].to_numpy());r["correct"]=np.nan
    r["segment"]=np.where(q.half.eq(2)&q.time_state.le(1),np.where(q.score_state.lt(4),"late_trailing",np.where(q.score_state.gt(4),"late_leading","late_tied")),"other")
    return r.groupby(["game_id","season","week","model","task","segment"],sort=False).agg(n=("loss","size"),loss_sum=("loss","sum"),secondary_sum=("secondary","sum"),correct_sum=("correct","sum")).reset_index()

def team_calibration(q,p,task,name,low,high):
    # Marginal calibration by actual offense and game-state group, not merely
    # league-wide average loss; include action distributions and support.
    frame=q[["team","opponent_team","season","week","half","score_state","time_state"]].copy()
    target=TASKS[task][0]
    frame["model"]=name;frame["task"]=task;frame["n"]=1
    if task=="call":
        for i,action in enumerate(["dropback","rush","punt","field_goal","kneel","spike"]):
            frame["pred_"+action]=p[:,i];frame["actual_"+action]=q[target].eq(i).astype(float)
    else:
        frame["pred_mean"]=p@np.arange(low,high+1)
        frame["actual_mean"]=q[target].astype(float)
    keys=["team","opponent_team","season","week","half","score_state","time_state","model","task"]
    return frame.groupby(keys,observed=True,sort=False).sum(numeric_only=True).reset_index()

def fit_task(h,q,year,week,task):
    target,low,high,edges,extra=TASKS[task]
    if task!="call":h=h.loc[h.action.lt(2)];q=q.loc[q.action.lt(2)]
    h=h.loc[h[target].notna()];q=q.loc[q[target].notna()]
    if h.empty or q.empty:raise ValueError("Empty task")
    labels,mapping=target_classes(h[target],low,high,edges)
    n=int(mapping.max()+1)
    shape=lift(h,q,target,low,high,mapping,extra)
    x,z,t=encode(h,q,task)
    rows=[];cal=[];times=[]
    def save(name,p):
        rows.append(record(q,p,target,low,high,task,name))
        cal.append(team_calibration(q,p,task,name,low,high))
    save("hist_frozen",league_hist(h,q,target,low,high,extra))
    w=recent_weight(h,year,week)
    for name,kind,scale,rec in LINEAR:
        start=time.perf_counter()
        a,b=x,z
        if kind!="none":
            a=sparse.hstack([x,t[kind][0]*scale],format="csr")
            b=sparse.hstack([z,t[kind][1]*scale],format="csr")
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always",ConvergenceWarning)
            model=LogisticRegression(C=.3,solver="lbfgs",max_iter=200,tol=1e-4)
            model.fit(a,labels,sample_weight=w if rec else None)
        prob=probability_expand(model.predict_proba(b),model.classes_,n)
        save(name,prob[:,mapping]*shape)
        times.append(dict(model=name,task=task,season=int(year),week=int(week),seconds=time.perf_counter()-start,
                          iterations=int(model.n_iter_.max()),convergence_warnings=sum(issubclass(v.category,ConvergenceWarning) for v in ws)))
    # Trees for policy decisions only; comparable league and team variants.
    if task in ("call","no_huddle"):
        for team in (False,True):
            name="tree_team" if team else "tree_league"
            start=time.perf_counter();a,b,cat=tree_features(h,q,task,team)
            model=HistGradientBoostingClassifier(max_iter=80,learning_rate=.1,max_leaf_nodes=23,min_samples_leaf=50,
                l2_regularization=10.,categorical_features=cat,early_stopping=False,random_state=42)
            model.fit(a,labels)
            prob=probability_expand(model.predict_proba(b),model.classes_,n)
            save(name,prob[:,mapping]*shape)
            times.append(dict(model=name,task=task,season=int(year),week=int(week),seconds=time.perf_counter()-start))
    return pd.concat(rows,ignore_index=True),times,pd.concat(cal,ignore_index=True)

def evaluate(p,s,out):
    p=p.copy();p["refit_week"]=((p.week-1)//4)*4+1
    frames=[];times=[]
    for (year,week),q in p.loc[p.season.ge(2017)].groupby(["season","refit_week"],sort=True):
        ids=release_history(s,year,week);h=p.loc[p.game_id.isin(ids)]
        if set(h.game_id)&set(q.game_id):raise ValueError("Future leakage")
        if not h.season.lt(year).where(h.season.ne(year),h.week.lt(week)).all():raise ValueError("Nonprior fold")
        start=time.perf_counter();results=[];cal=[]
        for task in TASKS:
            a,t,c=fit_task(h,q,year,week,task);results.append(a);times.extend(t);cal.append(c)
        v=pd.concat(results,ignore_index=True);frames.append(v)
        v.to_parquet(out/f"fold_{year}_{week:02d}.parquet",index=False)
        pd.concat(cal,ignore_index=True).to_parquet(out/f"calibration_{year}_{week:02d}.parquet",index=False)
        print("REGULARIZED_POLICY_FOLD",json.dumps(dict(season=int(year),week=int(week),train=len(h),test=len(q),seconds=time.perf_counter()-start)),flush=True)
    return pd.concat(frames,ignore_index=True),times

class Tests(unittest.TestCase):
    def test_probability(self):
        p=probability_expand(np.array([[.4,.6]]),[0,2],3)
        self.assertAlmostEqual(p.sum(),1);self.assertGreater(p[0,1],0)
    def test_integer_shape(self):
        h=pd.DataFrame(dict(yards=[-1,0,1,3,4],action=[0,0,1,1,1]))
        q=pd.DataFrame(dict(action=[0,1]))
        labels,m=target_classes(h.yards,-99,99,TASKS["yards"][3])
        shape=lift(h,q,"yards",-99,99,m,["action"])
        for k in np.unique(m):np.testing.assert_allclose(shape[:,m==k].sum(axis=1),1)
        pred=np.full((2,m.max()+1),1/(m.max()+1))
        np.testing.assert_allclose((pred[:,m]*shape).sum(axis=1),1)
    def test_weight(self):
        h=pd.DataFrame(dict(season=[2025,2025],week=[1,9]))
        w=recent_weight(h,2025,10);self.assertAlmostEqual(w[1]/w[0],2.)
    def test_state_no_outcome(self):
        p=pd.DataFrame(dict(down=[1,2],distance=[3,2],zone=[1,2],half=[1,2],score_state=[4,2],time_state=[3,0],
              ydstogo=[10,5],yardline_100=[20,50],score_differential=[0,-7],half_seconds_remaining=[1200,60],qtr=[1,4],
              team=["A","B"],opponent_team=["B","A"],action=[0,1],yards=[3,8],tempo=[30,5]))
        a,x,t=query_features(p,"call")
        q=p.assign(action=5,yards=99,tempo=900)
        b,y,u=query_features(q,"call")
        pd.testing.assert_frame_equal(a,b);np.testing.assert_array_equal(x,y)
        for k in t:pd.testing.assert_frame_equal(t[k],u[k])
        self.assertEqual(len(a),2)

def main():
    root=Path("reports");out=root/"regularized_play_policy";out.mkdir(parents=True,exist_ok=True)
    source=root/"team_play_policy/observed_actions.parquet"
    control=root/"team_play_policy/conditional_scores.parquet"
    schedule=root/"feature_family_ablation/retrieved_schedule.parquet"
    p=pd.read_parquet(source);s=pd.read_parquet(schedule)
    s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Invalid schedule")
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate action")
    x,t=evaluate(p,s,out)
    # Strong weekly refreshed historic control from the successful previous
    # run, same exact actions, game IDs and conditional scoring metrics.
    old=pd.read_parquet(control);old=old.loc[old.model.eq("league_state")].copy()
    x=pd.concat([x,old],ignore_index=True)
    key=["game_id","season","week","model","task","segment"]
    if x.duplicated(key).any():raise ValueError("Duplicate scores")
    rows=summarize(x)
    # Sum by team, season and actual urgency. Denominator retained; small
    # counts are reported rather than interpreted as reliable identities.
    cc=pd.concat([pd.read_parquet(f) for f in sorted(out.glob("calibration_*.parquet"))],ignore_index=True)
    cc["urgency"]=np.where(cc.half.eq(2)&cc.time_state.le(1),np.where(cc.score_state.lt(4),"late_trailing",np.where(cc.score_state.gt(4),"late_leading","late_tied")),"other")
    keys=["team","season","model","task","urgency"]
    cc.drop(columns=["week","half","score_state","time_state"]).groupby(keys,observed=True).sum(numeric_only=True).reset_index().to_csv(out/"team_calibration.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    pd.DataFrame(t).to_csv(out/"runtime.csv",index=False)
    x.to_parquet(out/"conditional_scores.parquet",index=False)
    report=dict(results=rows,timings=t,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (source,control,schedule)},
     limitations=["Refit every four nominal weeks, prior year and strictly released earlier weeks only. Weekly-refit archived league histogram is stronger timing control, frozen histogram isolates model change.",
       "Joint L2 multinomial regression uses league situational features and team effects, scaled team columns to increase penalty. Recency weighting and penalty strength fixed candidates, not asserted optimal. Trees use coarse categorical teams and continuous state.",
       "Yardage and tempo models estimate coarse classes; exact integer support reconstructed from prior-only within-class frequency shapes conditional on action/event. No assumed yardage distributions; class boundaries are research choices. No new outcome/terminal clock or simulated drive model.",
       "Held-out actual state, action/event (where appropriate) are conditional inputs; no causal or full-game validation. Historical folds inspected before; no production changes. Convergence warnings logged."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("REGULARIZED_POLICY_RESULTS",json.dumps([r for r in rows if r["segment"]=="all"]),flush=True)
    print("REGULARIZED_POLICY_URGENCY",json.dumps([r for r in rows if r["segment"] in ("late_leading","late_trailing") and r["task"] in ("call","tempo")]),flush=True)
    print("REGULARIZED_POLICY_RUNTIME",json.dumps(dict(seconds=sum(v["seconds"] for v in t),warnings=sum(v.get("convergence_warnings",0) for v in t))),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
