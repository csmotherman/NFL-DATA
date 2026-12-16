"""Team-specific conditional play policy, yardage and tempo benchmark.
Only historical observed actions; held-out pre-snap states are supplied for
conditional validation, not as pregame inputs. Not a full game simulator.
"""
from pathlib import Path
import json,hashlib,time,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from data_join_audit import play_masks
from data_contract import normalize_teams
from nfl_edge import configure_cache
from chronology_audit import kickoff_utc

FIELDS=list(dict.fromkeys(CORE+"home_team away_team qtr fixed_drive quarter_seconds_remaining pass_length".split()))
ACTIONS=["dropback","designed_rush","punt","field_goal","kneel","spike"]
BASIC=["down","distance"]
URGENCY=["half","score_state","time_state"]
STATE=BASIC+["zone"]+URGENCY
VARIANTS=["league_basic","league_state","offense","defense","offense_defense","offense_recent8","offense_defense_recent8"]
SHRINK=50.
def bin_state(p):
    p=p.copy()
    p["distance"]=np.digitize(p.ydstogo,[3,6,10])
    p["zone"]=np.digitize(p.yardline_100,[11,21,51])
    p["score_state"]=np.digitize(p.score_differential,[-14,-7,-3,0,1,4,8,15])
    p["time_state"]=np.digitize(p.half_seconds_remaining,[121,301,901])
    p["half"]=np.where(p.qtr.le(2),1,2)
    return p

def extract(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play key")
    p=p.sort_values(["game_id","play_id"])
    masks=play_masks(p)
    action=np.full(len(p),-1,int)
    conversion=p.two_point_attempt.eq(1)|p.extra_point_attempt.eq(1)
    for k,mask in enumerate([masks["dropback"],masks["designed_rush"],p.play_type.eq("punt"),p.play_type.eq("field_goal"),p.qb_kneel.eq(1)|p.play_type.eq("qb_kneel"),p.qb_spike.eq(1)|p.play_type.eq("qb_spike")]):
        action[np.asarray((mask&~conversion).fillna(False),dtype=bool)]=k
    p["action"]=action
    p=p.loc[p.action.ge(0)].copy()
    p["call_eligible"]=p.down.isin([1,2,3,4])&p.ydstogo.notna()&p.ydstogo.gt(0)&p.yardline_100.between(1,99)&p.score_differential.notna()&p.half_seconds_remaining.between(0,1800)&p.posteam.notna()&p.defteam.notna()
    # Next classified action in same observed possession/quarter; terminal
    # clock use is not measured by this statistic. No wall-clock claims.
    nxt=p.groupby("game_id")[["posteam","fixed_drive","qtr","quarter_seconds_remaining"]].shift(-1)
    gap=p.quarter_seconds_remaining-nxt.quarter_seconds_remaining
    same=p.posteam.eq(nxt.posteam)&p.fixed_drive.notna()&p.fixed_drive.eq(nxt.fixed_drive)&p.qtr.eq(nxt.qtr)
    p["tempo"]=gap.where(same&gap.between(0,900)&gap.eq(gap.round()))
    p["tempo_event"]=np.select([p.action.eq(1),p.sack.eq(1),p.qb_scramble.eq(1),p.complete_pass.eq(1),p.pass_attempt.eq(1)&p.complete_pass.eq(0)],[0,1,2,3,4],default=5)
    p["yards"]=p.yards_gained.where(p.yards_gained.between(-99,99)&p.yards_gained.eq(p.yards_gained.round()))
    p["no_huddle_obs"]=p.no_huddle.where(p.no_huddle.isin([0,1]))
    audit=dict(games=int(p.game_id.nunique()),actions=len(p),eligible=int(p.call_eligible.sum()),tempo_valid=int((p.call_eligible&p.action.lt(2)&p.tempo.notna()).sum()),
               yard_valid=int((p.call_eligible&p.action.lt(2)&p.yards.notna()).sum()),clock_reversals=int((same&gap.lt(0)).sum()))
    p=normalize_teams(p.loc[p.call_eligible].rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=bin_state(p)
    p=p.merge(s[["game_id","kickoff"]],on="game_id",validate="many_to_one")
    if p.kickoff.isna().any():raise ValueError("Missing kickoff")
    keep=["game_id","play_id","season","week","team","opponent_team","kickoff","action"]+STATE+["ydstogo","yardline_100","score_differential","half_seconds_remaining","qtr","yards","tempo","tempo_event","no_huddle_obs","shotgun","run_location","run_gap","pass_location","pass_length","complete_pass","sack","qb_scramble","interception","fumble_lost"]
    return p[keep],audit

def empirical(train,query,keys,target,low,high):
    n=high-low+1
    y=train[target].to_numpy(dtype=int)-low
    if (y<0).any() or (y>=n).any():raise ValueError("Target outside support")
    if not keys:
        hist=np.bincount(y,minlength=n).astype(float)
        return np.broadcast_to(hist,(len(query),n)).copy()
    ti=pd.MultiIndex.from_frame(train[keys]);qi=pd.MultiIndex.from_frame(query[keys])
    uniq=qi.unique()
    idx=uniq.get_indexer(ti);valid=idx>=0
    h=np.zeros((len(uniq),n),float)
    np.add.at(h,(idx[valid],y[valid]),1.)
    return h[uniq.get_indexer(qi)]

def shrink(h,parent,k=SHRINK):
    return (h+k*parent)/(h.sum(axis=1,keepdims=True)+k)

def recent(train,teamcol):
    g=train[[teamcol,"game_id","kickoff"]].drop_duplicates().sort_values(["kickoff","game_id"])
    keep=g.groupby(teamcol,sort=False).tail(8)[[teamcol,"game_id"]]
    return train.merge(keep,on=[teamcol,"game_id"],how="inner",validate="many_to_one")

def distributions(train,q,target,low,high,basic,full,urgency):
    if train.empty:raise ValueError("Empty history")
    root=empirical(train,q,[],target,low,high)
    root=(root+.001)/(root.sum(axis=1,keepdims=True)+.001*root.shape[1])
    basic_p=shrink(empirical(train,q,basic,target,low,high),root)
    league=shrink(empirical(train,q,full,target,low,high),basic_p)
    def team_dist(h,side):
        coarse=shrink(empirical(h,q,[side]+basic,target,low,high),basic_p)
        u=shrink(empirical(h,q,[side]+urgency,target,low,high),league)
        parent=np.sqrt(coarse*u);parent/=parent.sum(axis=1,keepdims=True)
        return shrink(empirical(h,q,[side]+full,target,low,high),parent)
    def combine(a,b):
        v=a*b/np.maximum(league,1e-12);return v/v.sum(axis=1,keepdims=True)
    o=team_dist(train,"team");de=team_dist(train,"opponent_team")
    ro=team_dist(recent(train,"team"),"team");rd=team_dist(recent(train,"opponent_team"),"opponent_team")
    return dict(zip(VARIANTS,[basic_p,league,o,de,combine(o,de),ro,combine(ro,rd)]))

def score(train,q,target,low,high,basic,full,urgency,task):
    train=train.loc[train[target].notna()];q=q.loc[q[target].notna()]
    if q.empty:return []
    vals=q[target].to_numpy(dtype=int)-low
    models=distributions(train,q,target,low,high,basic,full,urgency)
    out=[]
    for name,p in models.items():
        actual=p[np.arange(len(q)),vals]
        r=q[["game_id","season","week"]].copy()
        r["model"]=name;r["task"]=task
        if task in ("call","no_huddle"):
            r["loss"]=-np.log(np.maximum(actual,1e-12))
            r["secondary"]=np.square(p).sum(axis=1)-2*actual+1
            r["correct"]=(p.argmax(axis=1)==vals).astype(float)
        else:
            grid=np.arange(low,high+1)
            r["loss"]=np.square(np.cumsum(p,axis=1)-(grid[None,:]>=q[target].to_numpy()[:,None])).sum(axis=1)
            r["secondary"]=np.abs(p@grid-q[target].to_numpy())
            r["correct"]=np.nan
        # Store per-game and urgency-group scores; no target outcomes in fit.
        r["segment"]=np.where(q.half.eq(2)&q.time_state.le(1),np.where(q.score_state.lt(4),"late_trailing",np.where(q.score_state.gt(4),"late_leading","late_tied")),"other")
        out.append(r.groupby(["game_id","season","week","model","task","segment"],sort=False).agg(n=("loss","size"),loss_sum=("loss","sum"),secondary_sum=("secondary","sum"),correct_sum=("correct","sum")).reset_index())
    return out

def release_history(schedule,year,week):
    t=schedule.loc[schedule.season.eq(year)&schedule.week.eq(week)]
    if t.empty:raise ValueError("Missing target week")
    cut=t.kickoff.min()-pd.Timedelta(hours=7)
    return schedule.loc[schedule.season.ge(year-1)&((schedule.season.lt(year))|(schedule.season.eq(year)&schedule.week.lt(week)))&schedule.kickoff.lt(cut),"game_id"]

def evaluate(p,schedule,out):
    frames=[]
    for (year,week),te in p.loc[p.season.ge(2017)].groupby(["season","week"],sort=True):
        ids=release_history(schedule,year,week)
        h=p.loc[p.game_id.isin(ids)]
        if set(h.game_id)&set(te.game_id):raise ValueError("Future leakage")
        start=time.perf_counter()
        rows=score(h,te,"action",0,5,BASIC,STATE,URGENCY,"call")
        for target,low,high,task,extra in (("yards",-99,99,"yards",["action"]),("tempo",0,900,"tempo",["action","tempo_event"]),("no_huddle_obs",0,1,"no_huddle",[])):
            rows+=score(h.loc[h.action.lt(2)],te.loc[te.action.lt(2)],target,low,high,BASIC+extra,STATE+extra,URGENCY+extra,task)
        v=pd.concat(rows,ignore_index=True);frames.append(v)
        print("TEAM_POLICY_WEEK",json.dumps(dict(season=int(year),week=int(week),plays=len(te),prior_games=int(h.game_id.nunique()),seconds=time.perf_counter()-start)),flush=True)
        if week==te.week.iloc[0]:
            v.to_parquet(out/f"fold_{year}_{week:02d}.parquet",index=False)
    return pd.concat(frames,ignore_index=True)

def summarize(scores):
    rows=[]
    for window,z in (("2017_24",scores.loc[scores.season.between(2017,2024)]),("2025",scores.loc[scores.season.eq(2025)]),("2026",scores.loc[scores.season.eq(2026)])):
        for segment in ("all","late_trailing","late_leading","late_tied"):
            x=z if segment=="all" else z.loc[z.segment.eq(segment)]
            x=x.groupby(["game_id","model","task"],as_index=False)[["n","loss_sum","secondary_sum","correct_sum"]].sum()
            for task,g in x.groupby("task"):
                base=g.loc[g.model.eq("league_state"),["game_id","loss_sum","n"]].rename(columns={"loss_sum":"base","n":"bn"})
                for name,a in g.groupby("model"):
                    m=a.merge(base,on="game_id",validate="one_to_one")
                    if len(m)!=len(base) or not m.n.eq(m.bn).all():raise ValueError("Unmatched evaluation")
                    diff=(m.loss_sum-m.base).to_numpy();n=m.n.to_numpy()
                    rng=np.random.default_rng(42)
                    ix=rng.integers(len(m),size=(500,len(m)))
                    boot=diff[ix].sum(axis=1)/n[ix].sum(axis=1)
                    rows.append(dict(window=window,segment=segment,task=task,model=name,games=len(m),plays=int(n.sum()),
                        loss=float(m.loss_sum.sum()/n.sum()),secondary=float(m.secondary_sum.sum()/n.sum()),
                        accuracy=float(m.correct_sum.sum()/n.sum()) if task in ("call","no_huddle") else None,
                        delta=float(diff.sum()/n.sum()),delta95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def profiles(p):
    # Observed distributions with denominators. Do not label conditional
    # descriptive frequencies as causal estimates or future forecasts.
    a=p.loc[p.season.eq(2026)].copy()
    a["dropback"]=a.action.eq(0).astype(int);a["rush"]=a.action.eq(1).astype(int)
    a["scrimmage"]=a.action.lt(2).astype(int)
    a["clock_scrim"]=a.tempo.where(a.action.lt(2))
    a["yards_scrim"]=a.yards.where(a.action.lt(2))
    a["huddle_scrim"]=a.no_huddle_obs.where(a.action.lt(2))
    keys=["team","half","score_state","time_state"]
    g=a.groupby(keys,observed=True).agg(actions=("action","size"),dropbacks=("dropback","sum"),designed_rushes=("rush","sum"),scrimmage=("scrimmage","sum"),clock_n=("clock_scrim","count"),clock_sum=("clock_scrim","sum"),yards_n=("yards_scrim","count"),yards_sum=("yards_scrim","sum"),no_huddle_n=("huddle_scrim","count"),no_huddle_sum=("huddle_scrim","sum")).reset_index()
    g["dropback_rate"]=g.dropbacks/g.scrimmage.replace(0,np.nan)
    g["clock_seconds"]=g.clock_sum/g.clock_n.replace(0,np.nan)
    g["no_huddle_rate"]=g.no_huddle_sum/g.no_huddle_n.replace(0,np.nan)
    return g

class Tests(unittest.TestCase):
    def test_urgency(self):
        p=pd.DataFrame(dict(ydstogo=[10]*3,yardline_100=[50]*3,score_differential=[-7,-7,7],half_seconds_remaining=[100,100,100],qtr=[2,4,4]))
        a=bin_state(p)
        self.assertNotEqual(a.half.iloc[0],a.half.iloc[1]);self.assertNotEqual(a.score_state.iloc[1],a.score_state.iloc[2])
    def test_history(self):
        t=pd.DataFrame(dict(game_id=["past","same","late","future"],season=[2025]*4,week=[1,2,1,3],kickoff=pd.to_datetime(["2025-09-07T12:00Z","2025-09-14T12:00Z","2025-09-14T10:00Z","2025-09-21T12:00Z"],utc=True)))
        self.assertEqual(list(release_history(t,2025,2)),["past"])
    def test_hist(self):
        a=pd.DataFrame(dict(team=["A","A","B"],action=[0,1,0]));q=pd.DataFrame(dict(team=["A","B","C"]))
        np.testing.assert_array_equal(empirical(a,q,["team"],"action",0,1),[[1,1],[1,0],[0,0]])
    def test_probability(self):
        p=pd.DataFrame(dict(team=["A","A","B"],opponent_team=["B","B","A"],game_id=["1","1","2"],kickoff=pd.to_datetime(["2025-09-07","2025-09-07","2025-09-14"]),action=[0,1,0],down=[1,2,1],distance=[3,3,3],zone=[1,1,1],half=[1,2,2],score_state=[4,1,7],time_state=[3,0,0]))
        for a in distributions(p,p,"action",0,5,BASIC,STATE,URGENCY).values():
            np.testing.assert_allclose(a.sum(axis=1),1);self.assertTrue((a>0).all())

def main():
    root=Path("reports");out=root/"team_play_policy";out.mkdir(parents=True,exist_ok=True)
    src=root/"feature_family_ablation/retrieved_schedule.parquet"
    s=pd.read_parquet(src);s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    s=s.loc[s.season.ge(2016)&(s.season.lt(2026)|s.week.lt(15))]
    configure_cache(Path(".nfl_cache"))
    ps=[];audits=[]
    for yr,g in s.groupby("season"):
        raw=nfl.load_pbp([int(yr)]).select(FIELDS).to_pandas()
        p,a=extract(raw,g);a["season"]=int(yr);a["scheduled_games"]=len(g)
        if set(p.game_id)!=set(g.game_id):raise ValueError("PBP coverage mismatch "+str(yr))
        ps.append(p);audits.append(a)
        print("TEAM_POLICY_SOURCE",json.dumps(a),flush=True)
    p=pd.concat(ps,ignore_index=True)
    p.to_parquet(out/"observed_actions.parquet",index=False)
    profiles(p).to_csv(out/"observed_team_urgency_2026.csv",index=False)
    # Detailed observed run/pass location and depth; preserve counts and nulls
    # rather than equating outcome labels with original called concepts.
    for label,mask,fields in (("run",p.action.eq(1),["run_location","run_gap"]),("pass",p.action.eq(0),["pass_location","pass_length"])):
        q=p.loc[p.season.eq(2026)&mask]
        q.groupby(["team"]+STATE+fields,dropna=False,observed=True).size().rename("observations").reset_index().to_csv(out/f"observed_{label}_style_2026.csv",index=False)
    x=evaluate(p,s,out);x.to_parquet(out/"conditional_scores.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=audits,results=rows,actions=ACTIONS,shrinkage=SHRINK,
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src,out/"observed_actions.parquet"]},
        limitations=["Actual play-by-play observed classifications, not full called concepts. Dropbacks include scrambles and sacks. No inferred missing values for outcome or tempo labels.",
        "Weekly frozen prior-only schedule cutoff seven hours before earliest scheduled kickoff (one-hour forecast lead + six-hour assumed release delay). Current corrected data, not archived publication vintages.",
        "Conditional on actual held-out pre-snap state and, for yardage/tempo, observed action or outcome type. This tests policy submodels, not pregame forecasts or simulated game accuracy.",
        "Tempo is elapsed game-clock seconds to next classified action in same possession/quarter; not real-time pace, not terminal plays, and affected by clock stoppages. Raw observations not corrected; negative intervals excluded.",
        "Team/opponent contextual histograms shrink to league priors with fixed 50 pseudo-observations, recent window 8 games. Coarse bins and shrinkage are research choices. No new causal scheme, coaching, player or defensive coverage inference."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("TEAM_POLICY_RESULTS",json.dumps([r for r in rows if r["segment"]=="all"]),flush=True)
    print("TEAM_POLICY_URGENCY",json.dumps([r for r in rows if r["segment"] in ("late_leading","late_trailing") and r["task"] in ("call","tempo")]),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
