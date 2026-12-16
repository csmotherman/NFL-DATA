"""Observed play outcomes, conditional integer distributions and transition audit.

Uses the pinned action artifact; retrieves only additional raw source fields
needed for scoring, penalties, timeouts and next-action audit. All team profile
features are built from released prior games. Not yet a rules-complete simulator.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.ensemble import HistGradientBoostingClassifier
from chronology_audit import kickoff_utc
from nfl_edge import configure_cache
from team_play_policy_research import release_history,BASIC,STATE,empirical,shrink
from regularized_play_policy import target_classes,lift,probability_expand
KEY=["game_id","play_id"]
EXTRA=KEY+["penalty","touchdown","td_team","safety","posteam","defteam","posteam_timeouts_remaining",
           "defteam_timeouts_remaining","fixed_drive","field_goal_result","kick_distance"]
BASE=["rush","completion","incomplete","sack","scramble","interception","other_dropback"]
# Event = underlying observed result * 2 + lost fumble. Keep base outcome
# even on fumbles (completion/fumble is still a completion).
TASKS={"event":("event",0,13,None,["action"]),
       "yards":("yards",-99,99,[-10,-4,-1,0,1,3,5,8,12,20,35],["action","event"]),
       "tempo":("tempo",0,900,[1,5,10,15,20,25,30,35,40,45,60],["action","event","no_huddle_obs"]),
       "next_possession":("next_possession",0,2,None,["action","event","yards"])}
CAT={"event","next_possession"}
PRE=["down","ydstogo","yardline_100","score_differential","half_seconds_remaining","qtr",
     "posteam_timeouts_remaining","defteam_timeouts_remaining"]

def event_labels(p):
    f=p.fumble_lost
    # Preserve missing turnover flags as unknown, not a zero.
    valid=p.action.lt(2)&f.isin([0,1])
    is_int=p.interception.eq(1)
    base=np.select([p.action.eq(1),is_int,p.sack.eq(1),p.qb_scramble.eq(1),
                    p.complete_pass.eq(1),p.complete_pass.eq(0)&p.action.eq(0)],
                   [0,5,3,4,1,2],default=6)
    return pd.Series(2*base+f.fillna(0).to_numpy(),index=p.index).where(valid)

def next_state(down,dist,field,yards):
    """Simple clean scrimmage advance; caller handles scores/penalties/turnovers."""
    field2=field-yards
    converted=yards>=dist
    nd=np.where(converted,1,down+1)
    togo=np.where(converted,np.minimum(10,field2),dist-yards)
    return nd,togo,field2

def enrich(p,raw):
    raw=raw.loc[raw.game_id.isin(p.game_id)].copy().sort_values(KEY)
    if raw.duplicated(KEY).any():raise ValueError("Duplicate source plays")
    # Cumulative flags allow auditing penalties on intervening no-play rows.
    raw["penalty_here"]=raw.penalty.eq(1).astype(int)
    raw["penalties_through"]=raw.groupby("game_id").penalty_here.cumsum()
    z=p.merge(raw.drop(columns=["penalty"]),on=KEY,how="left",validate="one_to_one",indicator=True)
    if not z._merge.eq("both").all():raise ValueError("Unmatched pinned action")
    z=z.drop(columns="_merge").sort_values(KEY).reset_index(drop=True)
    z["event"]=event_labels(z)
    nextcols=["team","half","qtr","fixed_drive","down","ydstogo","yardline_100","half_seconds_remaining","penalties_through","penalty_here"]
    nxt=z.groupby("game_id")[nextcols].shift(-1)
    samehalf=z.half.eq(nxt.half)
    same=z.team.eq(nxt.team)
    z["next_possession"]=np.where(samehalf,np.where(same,0,1),2)
    z["next_field_position"]=nxt.yardline_100.where(samehalf&~same)
    z["next_gap"]= (z.half_seconds_remaining-nxt.half_seconds_remaining).where(samehalf)
    z["next_gap"]=z.next_gap.where(z.next_gap.between(0,1800))
    # This is elapsed game clock to the next eligible action; for changed
    # possession it includes intervening kickoffs, returns and admin events.
    z["off_td"]=z.touchdown.eq(1)&z.td_team.eq(z.posteam)
    z["def_td"]=z.touchdown.eq(1)&z.td_team.eq(z.defteam)
    z["score_event"]=z.touchdown.eq(1)|z.safety.eq(1)|z.field_goal_result.eq("made")
    z["intervening_penalty"]=(nxt.penalties_through-nxt.penalty_here-z.penalties_through+z.penalty_here).gt(0)
    clean=z.action.lt(2)&z.event.notna()&z.yards.notna()&samehalf&same&z.fixed_drive.notna()&z.fixed_drive.eq(nxt.fixed_drive)&~z.intervening_penalty&~z.score_event&z.interception.eq(0)&z.fumble_lost.eq(0)
    nd,dist,field=next_state(z.down,z.ydstogo,z.yardline_100,z.yards)
    z["clean_transition"]=clean
    z["down_match"]=clean&nd.eq(nxt.down) if isinstance(nd,pd.Series) else clean&(nd==nxt.down.to_numpy())
    z["distance_match"]=clean&(np.asarray(dist)==nxt.ydstogo.to_numpy())
    z["field_match"]=clean&(np.asarray(field)==nxt.yardline_100.to_numpy())
    z["state_match"]=z.down_match&z.distance_match&z.field_match
    for c in ("down","ydstogo","yardline_100","half_seconds_remaining","team"):
        z["next_"+c]=nxt[c]
    audit=dict(games=int(z.game_id.nunique()),actions=len(z),event_observed=int(z.event.notna().sum()),
         clean=int(clean.sum()),down_match=int(z.down_match.sum()),distance_match=int(z.distance_match.sum()),
         field_match=int(z.field_match.sum()),state_match=int(z.state_match.sum()),penalty_intervals=int(z.intervening_penalty.sum()),
         next_possession_switch=int(z.next_possession.eq(1).sum()),next_half_or_end=int(z.next_possession.eq(2).sum()),
         own_td=int(z.off_td.sum()),opp_td=int(z.def_td.sum()),timeout_off_known=int(z.posteam_timeouts_remaining.notna().sum()),
         timeout_def_known=int(z.defteam_timeouts_remaining.notna().sum()))
    return z,audit

def build_profiles(p,s):
    # Team/game totals; prior-only per-team last-eight-game history. All
    # rows used for training receive their own historical as-of features.
    a=p.loc[p.action.lt(2)].copy()
    a["dropback"]=a.action.eq(0).astype(int)
    a["event_n"]=a.event.notna().astype(int)
    a["completion"]=a.event.floordiv(2).eq(1).astype(int)
    a["sack_obs"]=a.event.floordiv(2).eq(3).astype(int)
    a["turnover"]=((a.event.floordiv(2).eq(5))|a.event.mod(2).eq(1)).astype(int)
    a["pass_n"]=a.action.eq(0).astype(int)
    a["rush_n"]=a.action.eq(1).astype(int)
    a["pass_y"]=a.yards.where(a.action.eq(0));a["rush_y"]=a.yards.where(a.action.eq(1))
    a["late"]=a.half.eq(2)&a.half_seconds_remaining.le(300)
    a["late_trail"]=a.late&a.score_differential.lt(0);a["late_lead"]=a.late&a.score_differential.gt(0)
    a["trail_drop"]=a.dropback.where(a.late_trail);a["lead_drop"]=a.dropback.where(a.late_lead)
    a["trail_tempo"]=a.tempo.where(a.late_trail);a["lead_tempo"]=a.tempo.where(a.late_lead)
    vals=["dropback","completion","sack_obs","turnover","pass_y","rush_y","tempo","no_huddle_obs","trail_drop","lead_drop","trail_tempo","lead_tempo"]
    # Denominators by metric, not averages of per-game rates.
    a["completion"]=a.completion.where(a.action.eq(0)&a.event.notna())
    a["sack_obs"]=a.sack_obs.where(a.action.eq(0)&a.event.notna())
    a["turnover"]=a.turnover.where(a.event.notna())
    features=[]
    for role,col in (("off","team"),("def","opponent_team")):
        g=a.groupby([col,"game_id"])[vals].agg(["sum","count"])
        g.columns=["__".join(c) for c in g.columns];g=g.reset_index().rename(columns={col:"club"})
        g=g.merge(s[["game_id","kickoff","season","week"]],on="game_id",validate="many_to_one")
        rows=[]
        for (yr,wk),current in s.loc[s.game_id.isin(p.game_id)].groupby(["season","week"],sort=True):
            prior=set(release_history(s,yr,wk))
            h=g.loc[g.game_id.isin(prior)].sort_values(["kickoff","game_id"]).groupby("club",sort=False).tail(8)
            agg=h.groupby("club")[[v+"__"+k for v in vals for k in ("sum","count")]].sum()
            r=pd.DataFrame(index=agg.index)
            for v in vals:
                count=agg[v+"__count"];r[role+"_"+v]=agg[v+"__sum"]/count.replace(0,np.nan)
                r[role+"_"+v+"_n"]=count
            r=r.reset_index();r["season"]=yr;r["week"]=wk;rows.append(r)
        t=pd.concat(rows,ignore_index=True)
        features.append(t.rename(columns={"club":col}))
    z=p.merge(features[0],on=["team","season","week"],how="left",validate="many_to_one")
    return z.merge(features[1],on=["opponent_team","season","week"],how="left",validate="many_to_one")

def matrix(h,q,extra,variant):
    cols=PRE+extra
    if variant=="profile":
        cols += [c for c in h if c.startswith(("off_","def_")) and c not in ("off_td","def_td")]
    x=h[cols].to_numpy(float);y=q[cols].to_numpy(float);cat=[False]*len(cols)
    if variant in ("identity","profile"):
        for c in ("team","opponent_team"):
            ids={v:i for i,v in enumerate(sorted(h[c].unique()))}
            x=np.column_stack([x,h[c].map(ids).fillna(-1)])
            y=np.column_stack([y,q[c].map(ids).fillna(-1)]);cat.append(True)
    return x,y,cat

def task_rows(p,task,target):
    # All four benchmarks use observed legal scrimmage actions. The next-
    # possession label is conditional on generated event and yards, not a
    # stand-alone game prediction. No unsupported missing-event imputation.
    z=p.loc[p.action.lt(2)&p.event.notna()&p[target].notna()].copy()
    if task=="tempo":z=z.loc[z.no_huddle_obs.notna()]
    if task=="next_possession":z=z.loc[z.yards.notna()]
    return z

def histogram(h,q,target,low,high,extra):
    # Prior-only control: existing coarse situational backoff. Extra
    # continuous yardage is binned for next-possession baseline.
    h=h.copy();q=q.copy();keys=[]
    for c in extra:
        k=c
        if c=="yards":
            k="yards_bucket"
            h[k]=np.digitize(h.yards,[-5,0,1,3,5,10,20]);q[k]=np.digitize(q.yards,[-5,0,1,3,5,10,20])
        keys.append(k)
    root=empirical(h,q,[],target,low,high)+.001;root/=root.sum(axis=1,keepdims=True)
    a=shrink(empirical(h,q,keys,target,low,high),root) if keys else root
    b=shrink(empirical(h,q,BASIC+keys,target,low,high),a)
    return shrink(empirical(h,q,STATE+keys,target,low,high),b)

def metrics(q,p,task,target,low,high,name):
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1):raise ValueError("Invalid probabilities")
    y=q[target].to_numpy(int)-low;actual=p[np.arange(len(q)),y]
    r=q[["game_id","season","week"]].copy();r["task"]=task;r["model"]=name
    r["segment"]=np.where(q.half.eq(2)&q.time_state.le(1),np.where(q.score_state.lt(4),"late_trailing",np.where(q.score_state.gt(4),"late_leading","late_tied")),"other")
    if task in CAT:
        r["loss"]=-np.log(np.maximum(actual,1e-12));r["secondary"]=np.square(p).sum(axis=1)-2*actual+1
        r["correct"]=(p.argmax(axis=1)==y).astype(float)
    else:
        grid=np.arange(low,high+1)
        r["loss"]=np.square(np.cumsum(p,axis=1)-(grid[None,:]>=q[target].to_numpy()[:,None])).sum(axis=1)
        r["secondary"]=np.abs(p@grid-q[target].to_numpy());r["correct"]=0.
    return r.groupby(["game_id","season","week","task","model","segment"],sort=False).agg(n=("loss","size"),loss_sum=("loss","sum"),secondary_sum=("secondary","sum"),correct_sum=("correct","sum")).reset_index()

def evaluate(p,s,out):
    p=p.copy();p["refit_week"]=((p.week-1)//4)*4+1
    rows=[];times=[]
    for (yr,wk),q0 in p.loc[p.season.ge(2017)].groupby(["season","refit_week"],sort=True):
        h0=p.loc[p.game_id.isin(release_history(s,yr,wk))]
        if set(h0.game_id)&set(q0.game_id):raise ValueError("Leakage")
        start=time.perf_counter();fold=[]
        for task,(target,lo,hi,edges,extra) in TASKS.items():
            h=task_rows(h0,task,target);q=task_rows(q0,task,target)
            if h.empty or q.empty:raise ValueError("Empty fold")
            labels,mapping=target_classes(h[target],lo,hi,edges)
            shape=lift(h,q,target,lo,hi,mapping,[c for c in extra if c!="yards"])
            fold.append(metrics(q,histogram(h,q,target,lo,hi,extra),task,target,lo,hi,"histogram"))
            for variant in ("league","identity","profile"):
                tick=time.perf_counter();a,b,cat=matrix(h,q,extra,variant)
                model=HistGradientBoostingClassifier(max_iter=60,learning_rate=.12,max_leaf_nodes=23,min_samples_leaf=80,
                            l2_regularization=15.,categorical_features=cat,early_stopping=False,random_state=42)
                model.fit(a,labels)
                prob=probability_expand(model.predict_proba(b),model.classes_,int(mapping.max()+1))
                fold.append(metrics(q,prob[:,mapping]*shape,task,target,lo,hi,"tree_"+variant))
                times.append(dict(season=int(yr),week=int(wk),task=task,model=variant,seconds=time.perf_counter()-tick))
        f=pd.concat(fold,ignore_index=True);rows.append(f)
        f.to_parquet(out/f"fold_{yr}_{wk:02d}.parquet",index=False)
        print("PLAY_OUTCOME_FOLD",json.dumps(dict(season=int(yr),week=int(wk),train=len(h0),test=len(q0),seconds=time.perf_counter()-start)),flush=True)
    return pd.concat(rows,ignore_index=True),times

def summarize(x):
    out=[]
    for window,p in (("2017_24",x.loc[x.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for segment in ("all","late_trailing","late_leading","late_tied"):
            z=p if segment=="all" else p.loc[p.segment.eq(segment)]
            z=z.groupby(["game_id","task","model"],as_index=False)[["n","loss_sum","secondary_sum","correct_sum"]].sum()
            for task,g in z.groupby("task"):
                base=g.loc[g.model.eq("tree_league"),["game_id","n","loss_sum"]].rename(columns={"n":"base_n","loss_sum":"base_loss"})
                for name,a in g.groupby("model"):
                    v=a.merge(base,on="game_id",validate="one_to_one")
                    if len(v)!=len(base) or not v.n.eq(v.base_n).all():raise ValueError("Unmatched outcomes")
                    n=v.n.to_numpy();d=(v.loss_sum-v.base_loss).to_numpy()
                    ix=np.random.default_rng(42).integers(len(v),size=(500,len(v)))
                    out.append(dict(window=window,segment=segment,task=task,model=name,games=len(v),plays=int(n.sum()),
                      loss=float(v.loss_sum.sum()/n.sum()),secondary=float(v.secondary_sum.sum()/n.sum()),
                      accuracy=float(v.correct_sum.sum()/n.sum()) if task in CAT else None,
                      delta=float(d.sum()/n.sum()),delta95=np.quantile(d[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975]).tolist()))
    return out

class Tests(unittest.TestCase):
    def test_state(self):
        d,t,f=next_state(np.array([1,2,3]),np.array([10,6,2]),np.array([80,76,3]),np.array([4,8,2]))
        np.testing.assert_array_equal(d,[2,1,1]);np.testing.assert_array_equal(t,[6,10,1]);np.testing.assert_array_equal(f,[76,68,1])
    def test_event(self):
        p=pd.DataFrame(dict(action=[0,0,0,1,0],fumble_lost=[0,1,0,0,np.nan],interception=[0,0,1,0,0],sack=[0,0,0,0,0],qb_scramble=[0,0,0,0,0],complete_pass=[1,1,0,0,1]))
        np.testing.assert_array_equal(event_labels(p).iloc[:4],[2,3,10,0]);self.assertTrue(np.isnan(event_labels(p).iloc[-1]))
    def test_profile_leakage(self):
        # Feature matrix for event excludes observed yards, turnover and tempo.
        p=pd.DataFrame({k:[1.] for k in PRE+["action"]}).assign(team="A",opponent_team="B",event=2,yards=3,tempo=30)
        a,b,_=matrix(p,p,["action"],"identity")
        q=p.assign(event=10,yards=-10,tempo=0)
        _,c,_=matrix(p,q,["action"],"identity")
        np.testing.assert_array_equal(b,c)

def main():
    root=Path("reports");out=root/"play_outcome_research";out.mkdir(parents=True,exist_ok=True)
    source=root/"team_play_policy/observed_actions.parquet";schedule=root/"feature_family_ablation/retrieved_schedule.parquet"
    p=pd.read_parquet(source);s=pd.read_parquet(schedule);s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Invalid schedule")
    configure_cache(Path(".nfl_cache"))
    rows=[];audit=[]
    for yr,g in p.groupby("season",sort=True):
        raw=nfl.load_pbp([int(yr)]).select(EXTRA).to_pandas()
        z,a=enrich(g,raw);a["season"]=int(yr);audit.append(a);rows.append(z)
        print("PLAY_OUTCOME_SOURCE",json.dumps(a),flush=True)
        z.loc[z.clean_transition&~z.state_match,KEY+["team","down","ydstogo","yardline_100","yards","next_down","next_ydstogo","next_yardline_100","down_match","distance_match","field_match"]].to_csv(out/f"transition_mismatches_{yr}.csv",index=False)
    z=pd.concat(rows,ignore_index=True)
    z=build_profiles(z,s);z.to_parquet(out/"observed_outcome_transitions.parquet",index=False)
    # Actual joint outcome and scoring marks, retained for future sampling.
    z.groupby(["season","action","event","score_event","next_possession"],dropna=False).size().rename("n").reset_index().to_csv(out/"outcome_counts.csv",index=False)
    # Raw empirical next-possession starting position and game-clock gaps.
    z.loc[z.next_possession.eq(1),KEY+["season","week","team","opponent_team","action","event","yards","next_field_position","next_gap","score_event"]].to_parquet(out/"possession_switches.parquet",index=False)
    scores,t=evaluate(z,s,out);scores.to_parquet(out/"conditional_scores.parquet",index=False)
    r=summarize(scores);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=audit,results=r,runtime=t,sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in (source,schedule)},
      limitations=["Outcome labels are observed play result classes, not called routes or coverage. Lost fumble is a separate bit preserving underlying play type. Missing outcomes excluded with denominators.",
      "Four-week frozen walk-forward, six-hour assumed release plus one-hour forecast lead; prior-only rolling-eight-team-game numerator/denominator profiles including pass/rush efficiency, late lead/trail choices and tempo. Historical source vintages unavailable.",
      "Yardage/tempo conditional on observed generated-in-future event; tempo additionally conditional on observed no-huddle. Next-possession conditional on observed event and yards. Not independently composable without joint validation.",
      "Transition audit only for clean same-possession scrimmage advances; excludes observed scoring, turnovers, penalties on the current/intervening rows and possession/half boundaries. Mismatches exported, no forced reconciliation.",
      "Next eligible action clock gap across possessions includes kickoffs/returns/administration, not play duration. End-half category denotes no next eligible action in that half. No exact terminal time, special teams or rules-complete engine yet.",
      "Boosted tree choices fixed, team profiles/identity tested against league control; no presumption that matchup effects improve forecasts. Previously inspected folds, no prospective claim or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PLAY_OUTCOME_RESULTS",json.dumps([v for v in r if v["segment"]=="all"]),flush=True)
    print("PLAY_OUTCOME_URGENCY",json.dumps([v for v in r if v["segment"] in ("late_leading","late_trailing")]),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
