"""Chronological regulation possession benchmark.

A drive-block empirical simulator, not a play-by-play or rules-complete engine.
Prior-only transitions; same rich pregame anchor and common OT extension.
"""
from pathlib import Path
import json,hashlib,time,unittest,zlib
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.isotonic import IsotonicRegression
from data_contract import normalize_teams
from data_join_audit import play_masks
from football_drive_audit import scoring_ledger
from nfl_edge import configure_cache
from long_game_benchmark import KEY,Y
from advanced_game_tournament import distribution,matched_summary
from final_score_research import validate,FINAL,compress,extend,ot_kernel,grade_one,aggregate_keys
from structured_score_research import FIELDS,mix

N=10000
MODEL="rich_half3"
COLS=list(dict.fromkeys(FIELDS+["game_seconds_remaining","quarter_seconds_remaining"]))
# Arrays: duration, own score, opponent score, eligible scrimmage snaps,
# next block on same team (rather than always assuming alternating possession).
ATTR=["seconds","own_points","opp_points","snaps","same_next"]
def clock_band(t):
    return np.where(t<=120,0,np.where(t<=300,1,2))
def score_band(m):
    return np.digitize(m,[-8,0,1,9])

def repair_clock(game_clock,quarter_clock,qtr,half):
    """Audit raw clocks; fallback, bounded interpolation, monotone repair.
    Unreliable halves excluded from transition pools, not evaluation truth.
    """
    qtr=np.asarray(qtr,int)
    raw=np.asarray(game_clock,float)-(1800 if half==1 else 0)
    qraw=np.asarray(quarter_clock,float)
    low=np.where(qtr%2==1,900.,0.);high=low+900.
    if len(raw)==0 or not np.isin(qtr,[2*half-1,2*half]).all():
        raise ValueError("Invalid half/quarter membership")
    # Some historical play IDs are not chronological in quarter labels.
    # Preserve ledger order; never sort by repaired timestamps to manufacture
    # a possession sequence. Quarantine the whole half from transition fits.
    reversals=np.r_[False,np.diff(qtr)<0]
    unordered=bool(reversals.any())
    good=np.isfinite(raw)&(raw>=low)&(raw<=high)
    qgood=np.isfinite(qraw)&(qraw>=0)&(qraw<=900)
    alternative=qraw+low
    conflict=good&qgood&(np.abs(raw-alternative)>1)
    chosen=np.where(good,raw,np.where(qgood,alternative,np.nan))
    missing=~np.isfinite(chosen)
    ix=np.arange(len(raw))
    filled=np.interp(ix,np.r_[-1,ix[~missing],len(raw)],
                    np.r_[1800.,chosen[~missing],0.])
    filled=np.clip(filled,low,high)
    repaired=IsotonicRegression(increasing=False,y_min=0,y_max=1800).fit_transform(ix,filled)
    # Quarter-specific clipping after isotonic regression would reintroduce
    # reversals when the source labels themselves are unordered. Use only
    # half bounds in that case, for audit placeholders, never training.
    repaired=np.clip(np.rint(repaired),0 if unordered else low,1800 if unordered else high).astype(int)
    if (np.diff(repaired)>0).any():raise ValueError("Clock repair violated chronology")
    shift=np.abs(repaired-filled)
    eligible=bool(not unordered and missing.sum()<=2 and not missing.all() and not conflict.any() and shift.max()<=30)
    metrics=dict(quarter_reversals=int(reversals.sum()),raw_missing=int((~np.isfinite(raw)).sum()),
                 raw_out_of_quarter=int((np.isfinite(raw)&~good).sum()),
                 raw_increases=int((np.diff(raw)>0).sum()),
                 quarter_fallback=int((~good&qgood).sum()),clock_conflicts=int(conflict.sum()),
                 interpolated=int(missing.sum()),monotone_adjusted=int((shift>0).sum()),
                 max_monotone_shift=float(shift.max()),clock_eligible=int(eligible))
    changed=~good|conflict|missing|(shift>0)|reversals
    details=[dict(block=int(i),raw_game_half_clock=None if not np.isfinite(raw[i]) else float(raw[i]),
                  quarter_clock=None if not np.isfinite(qraw[i]) else float(qraw[i]),
                  repaired_clock=int(repaired[i]),quarter=int(qtr[i]),
                  fallback=bool(not good[i] and qgood[i]),conflict=bool(conflict[i]),
                  interpolated=bool(missing[i]),quarter_reversal=bool(reversals[i]),monotone_shift=float(shift[i]))
             for i in np.flatnonzero(changed)]
    return repaired,metrics,details

def reconstruct(raw,d):
    p=normalize_teams(raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(d.game_id)].copy())
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
    p=scoring_ledger(p).sort_values(["game_id","play_id"])
    if (p.unknown_score_flag|p.negative_delta).any():raise ValueError("Invalid scoring ledger")
    p=p.loc[p.qtr.between(1,4)].copy()
    p["half"]=np.where(p.qtr<=2,1,2)
    p["scrim"]=play_masks(p)["scrimmage"]
    p["legal"]=p.scrim|p.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])
    out=[];audit=[];truth=[];clock_audit=[];clock_details=[]
    for gid,g in p.groupby("game_id",sort=False):
        hp=ap=0;halfscore=None;first=None;block_count=np.zeros(2,int);snap_count=np.zeros(2,int)
        pre=0;zero=0;missing=0
        for half,h in g.groupby("half",sort=True):
            z=h.loc[h.legal].copy()
            valid=z.fixed_drive.notna()&z.posteam.isin([h.home_team.iloc[0],h.away_team.iloc[0]])
            missing+=int((~valid).sum());z=z.loc[valid].copy()
            if z.empty:raise ValueError("No legal half blocks")
            change=z.fixed_drive.ne(z.fixed_drive.shift())|z.posteam.ne(z.posteam.shift())
            z["block"]=change.cumsum()-1
            start=z.groupby("block",sort=True).head(1)
            ids=start.play_id.to_numpy();home=start.posteam.eq(start.home_team).to_numpy()
            clock,metrics,details=repair_clock(start.game_seconds_remaining,start.quarter_seconds_remaining,start.qtr,half)
            clock_audit.append(dict(game_id=gid,half=int(half),**metrics))
            for item in details:
                clock_details.append(dict(game_id=gid,half=int(half),play_id=int(ids[item["block"]]),**item))
            # Allocate all scoring events between consecutive legal starts.
            # Opening kickoff scores are assigned to the first block, and
            # the initial block starts at half kickoff. Explicitly audit.
            ev=h.loc[h.scoring_event]
            index=np.searchsorted(ids,ev.play_id.to_numpy(),side="right")-1
            pre+=int((index<0).sum());index=np.maximum(index,0)
            ph=np.bincount(index,weights=ev.home_delta.fillna(0).to_numpy(),minlength=len(ids)).astype(int)
            pa=np.bincount(index,weights=ev.away_delta.fillna(0).to_numpy(),minlength=len(ids)).astype(int)
            snaps=z.groupby("block").scrim.sum().to_numpy(int)
            clock[0]=1800
            duration=clock-np.r_[clock[1:],0]
            zero+=int((duration==0).sum())
            if first is None:first=int(home[0])
            for i in range(len(ids)):
                side=0 if home[i] else 1
                own=ph[i] if home[i] else pa[i];opp=pa[i] if home[i] else ph[i]
                margin=hp-ap if home[i] else ap-hp
                out.append(dict(game_id=gid,half=int(half),side=side,remaining=int(clock[i]),
                    margin=int(margin),seconds=int(max(1,duration[i])),own_points=int(own),opp_points=int(opp),
                    snaps=int(snaps[i]),same_next=int(i+1<len(ids) and home[i]==home[i+1]),clock_eligible=metrics["clock_eligible"]))
                hp+=int(ph[i]);ap+=int(pa[i]);block_count[side]+=1;snap_count[side]+=snaps[i]
            if half==1:halfscore=(hp,ap)
        if halfscore is None:raise ValueError("Missing first half")
        truth.append(dict(game_id=gid,home_points=hp,away_points=ap,half_home=halfscore[0],half_away=halfscore[1],
            home_blocks=int(block_count[0]),away_blocks=int(block_count[1]),home_snaps=int(snap_count[0]),away_snaps=int(snap_count[1]),first_home=first))
        audit.append(dict(game_id=gid,prestart_scoring=pre,zero_duration=zero,missing_legal_snaps=missing))
    b=pd.DataFrame(out);t=pd.DataFrame(truth);a=pd.DataFrame(audit)
    if set(t.game_id)!=set(d.game_id):raise ValueError("Missing source games")
    np.testing.assert_array_equal(t.set_index("game_id").loc[d.game_id,Y],d[Y])
    return b,t,a,pd.DataFrame(clock_audit),pd.DataFrame(clock_details,columns=["game_id","half","play_id","block","raw_game_half_clock","quarter_clock","repaired_clock","quarter","fallback","conflict","interpolated","quarter_reversal","monotone_shift"])

def build_pools(b,t,d,yr):
    games=set(d.loc[d.season.between(yr-3,yr-1),"game_id"])
    x=b.loc[b.game_id.isin(games)&b.clock_eligible.eq(1)].copy();hist=t.loc[t.game_id.isin(games)]
    if len(hist)<250:raise ValueError("Insufficient prior data")
    x["clock"]=clock_band(x.remaining.to_numpy());x["state"]=score_band(x.margin.to_numpy())
    # Terminal same_next is irrelevant at halftime. Condition on clock
    # in both control and state variants to isolate score-state effects.
    pools={}
    for cb in range(3):
        v=x.loc[x.clock.eq(cb)]
        allv=v[ATTR].to_numpy(int)
        if len(allv)==0:raise ValueError("Empty clock pool")
        pools[(cb,-1)]=allv
        for sb in range(5):
            local=v.loc[v.state.eq(sb),ATTR].to_numpy(int)
            pools[(cb,sb)]=local if len(local)>=100 else allv
    # Prior orientation-specific point averages for a modest anchor tilt.
    mu=hist[Y].mean().to_numpy(float);blocks=hist[["home_blocks","away_blocks"]].mean().to_numpy(float)
    return pools,mu,blocks,float(hist.first_home.mean())

def cdf_pool(arr,theta):
    logw=arr[:,1]*theta[0]+arr[:,2]*theta[1]
    w=np.exp(logw-logw.max());w/=w.sum()
    c=np.cumsum(w);c[-1]=1.
    return arr,c

def prepare(pools,anchor,mu,blocks):
    # Approximate exponential tilt of the observed scoring marks towards
    # pregame scoring anchors. Not an exact mean constraint. Strong cap
    # avoids unstable reweighting; anchor error is measured in outputs.
    ref=pools[(2,-1)];variance=max(float(np.var(ref[:,1]+ref[:,2])),1.)
    tilt=np.clip((np.asarray(anchor)-mu)/blocks/variance,-.18,.18)
    result={}
    for side in range(2):
        for k,v in pools.items():
            result[(side,*k)]=cdf_pool(v,[tilt[side],tilt[1-side]])
    return result

def simulate(pools,first_home,rng,state,n=N):
    scores=np.zeros((n,2),np.int32);blocks=np.zeros_like(scores);snaps=np.zeros_like(scores)
    first=np.where(rng.random(n)<first_home,0,1);halfscore=None;truncated=np.zeros(n,int)
    for half in (1,2):
        remaining=np.full(n,1800,int);side=first.copy() if half==1 else 1-first
        for iteration in range(150):
            active=np.flatnonzero(remaining>0)
            if not len(active):break
            own=side[active];opp=1-own
            cb=clock_band(remaining[active]);sb=score_band(scores[active,own]-scores[active,opp])
            # Fixed 25% broad fallback within the same clock band.
            if state:sb=np.where(rng.random(len(active))<.25,-1,sb)
            else:sb=np.full(len(active),-1,int)
            draw=np.empty((len(active),len(ATTR)),int)
            for s in (0,1):
                for c in range(3):
                    for k in (range(-1,5) if state else (-1,)):
                        ix=np.flatnonzero((own==s)&(cb==c)&(sb==k))
                        if len(ix):
                            a,cdf=pools[(s,c,k)]
                            draw[ix]=a[np.searchsorted(cdf,rng.random(len(ix)),side="right")]
            duration=draw[:,0];left=remaining[active];complete=duration<=left
            if (duration<=0).any():raise ValueError("Invalid transition")
            # Incomplete sampled blocks run to the half boundary without
            # crediting an unobserved future score. Snaps scaled by time.
            truncated[active]+=~complete
            scores[active,own]+=np.where(complete,draw[:,1],0)
            scores[active,opp]+=np.where(complete,draw[:,2],0)
            blocks[active,own]+=1
            snaps[active,own]+=np.where(complete,draw[:,3],np.floor(draw[:,3]*left/np.maximum(duration,1))).astype(int)
            remaining[active]-=np.minimum(duration,left)
            side[active]=np.where(draw[:,4]==1,own,opp)
        if (remaining>0).any():raise ValueError("Simulation failed to finish half")
        if half==1:halfscore=scores.copy()
    return scores,halfscore,blocks,snaps,truncated

def seed(gid,label):
    return np.random.default_rng(zlib.crc32((str(gid)+"|"+label).encode()))
def grade_reg(a,w,r,label):
    ot=float(w[a[:,0]==a[:,1]].sum());actual=int(r.home_points==r.away_points)
    return dict(game_id=r.game_id,season=int(r.season),week=int(r.week),model=label,
        ot_prob=ot,ot_actual=actual,ot_brier=(ot-actual)**2,**grade_one(a,w,r.home_points,r.away_points))
def evaluate(d,p,b,t):
    reg=[];final=[];scripts=[];runtime=[]
    g=p.loc[p.model.eq(MODEL)].merge(d[["game_id"]+FINAL],on="game_id",validate="one_to_one").merge(t.drop(columns=Y),on="game_id",validate="one_to_one")
    hist=d[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    for yr,te in g.groupby("season",sort=True):
        h=g.loc[g.season.between(yr-3,yr-1)]
        if len(h)<250:continue
        pools,mu,volume,first=build_pools(b,t,d,yr)
        start=time.perf_counter()
        for r in te.itertuples(index=False):
            a,w=distribution(r,h,True);a,w=compress(a,w)
            inc,prob=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
            supports={"empirical":(a,w)}
            prepared=prepare(pools,[r.ph,r.pa],mu,volume)
            for label,state in (("clock_only",False),("clock_state",True)):
                s,half,blocks,snaps,trunc=simulate(prepared,first,seed(r.game_id,label),state)
                q,z=compress(s,np.full(N,1/N));supports[label]=(q,z);supports["hybrid_"+label]=mix(a,w,q,z)
                row=dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=label,
                         truncated_mean=float(trunc.mean()),anchor_home=float(r.ph),anchor_away=float(r.pa))
                for k,v,actual in (("score",s,[r.home_points,r.away_points]),("half",half,[r.half_home,r.half_away]),
                    ("blocks",blocks,[r.home_blocks,r.away_blocks]),("snaps",snaps,[r.home_snaps,r.away_snaps])):
                    for j,side in enumerate(("home","away")):
                        row[side+"_"+k+"_pred"]=float(v[:,j].mean());row[side+"_"+k+"_actual"]=int(actual[j])
                        row[side+"_"+k+"_mae"]=float(abs(v[:,j].mean()-actual[j]))
                scripts.append(row)
            for label,(q,z) in supports.items():
                reg.append(grade_reg(q,z,r,label));v,k=extend(q,z,inc,prob)
                final.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=label,**grade_one(v,k,r.home_score,r.away_score)))
        runtime.append(dict(season=int(yr),games=len(te),seconds=time.perf_counter()-start))
        print("CLOCK_RUNTIME",json.dumps(runtime[-1]),flush=True)
    return pd.DataFrame(reg),pd.DataFrame(final),pd.DataFrame(scripts),runtime

class Tests(unittest.TestCase):
    def test_clock_repair_fallback(self):
        c,m,detail=repair_clock([3600,np.nan,2400,2100],[900,800,600,300],[1,1,2,2],1)
        np.testing.assert_array_equal(c,[1800,1700,600,300])
        self.assertEqual(m["quarter_fallback"],1);self.assertEqual(m["clock_eligible"],1)
    def test_clock_repair_increase(self):
        c,m,detail=repair_clock([1000,800,810,20],[100,800,810,20],[3,4,4,4],2)
        self.assertTrue((np.diff(c)<=0).all());self.assertEqual(m["raw_increases"],1)
        self.assertEqual(m["clock_eligible"],1)
    def test_clock_quarantine(self):
        c,m,detail=repair_clock([1700,1000,1600,20],[800,100,700,20],[3,3,3,4],2)
        self.assertTrue((np.diff(c)<=0).all());self.assertEqual(m["clock_eligible"],0)
        c,m,detail=repair_clock([np.nan,np.nan],[np.nan,np.nan],[1,2],1)
        self.assertEqual(m["clock_eligible"],0)

    def test_out_of_order_quarter_quarantine(self):
        c,m,detail=repair_clock([3600,2200,2900,1800],[900,400,200,0],[1,2,1,2],1)
        self.assertEqual(m["quarter_reversals"],1)
        self.assertEqual(m["clock_eligible"],0)
        self.assertTrue((np.diff(c)<=0).all())
        self.assertTrue(any(v["quarter_reversal"] for v in detail))
        self.assertTrue(((c>=0)&(c<=1800)).all())
    def test_quarantined_half_excluded(self):
        d=pd.DataFrame({"game_id":[str(i) for i in range(300)],"season":[2024]*300})
        t=d[["game_id"]].assign(home_points=20,away_points=20,home_blocks=10,away_blocks=10,first_home=1)
        rows=[]
        for gid in d.game_id:
            for rem in (60,240,600):
                rows.append(dict(game_id=gid,remaining=rem,margin=0,seconds=10,own_points=3,opp_points=0,snaps=1,same_next=0,clock_eligible=1))
        rows.append(dict(game_id="0",remaining=600,margin=0,seconds=999,own_points=99,opp_points=0,snaps=1,same_next=0,clock_eligible=0))
        pools,*_=build_pools(pd.DataFrame(rows),t,d,2025)
        self.assertFalse((pools[(2,-1)][:,1]==99).any())

    def test_clock_and_score(self):
        a=np.array([[300,3,0,5,0]])
        pools={(s,c,k):(a,np.ones(1)) for s in (0,1) for c in range(3) for k in range(-1,5)}
        score,half,blocks,snaps,trunc=simulate(pools,1.,np.random.default_rng(1),True,10)
        np.testing.assert_array_equal(score,np.full((10,2),18));np.testing.assert_array_equal(half,np.full((10,2),9))
        np.testing.assert_array_equal(blocks,np.full((10,2),6));np.testing.assert_array_equal(snaps,np.full((10,2),30))
        self.assertFalse(trunc.any())
    def test_terminal(self):
        a=np.array([[2000,7,0,10,0]])
        pools={(s,c,k):(a,np.ones(1)) for s in (0,1) for c in range(3) for k in range(-1,5)}
        score,half,blocks,snaps,trunc=simulate(pools,1.,np.random.default_rng(1),False,10)
        self.assertFalse(score.any());np.testing.assert_array_equal(trunc,np.full(10,2))
    def test_opp_score(self):
        a=np.array([[1800,0,7,1,1]])
        pools={(s,c,k):(a,np.ones(1)) for s in (0,1) for c in range(3) for k in range(-1,5)}
        score,half,*_=simulate(pools,1.,np.random.default_rng(1),False,10)
        np.testing.assert_array_equal(half,np.tile([0,7],(10,1)));np.testing.assert_array_equal(score,np.full((10,2),7))
def main():
    root=Path("reports");out=root/"clock_simulation_research";out.mkdir(parents=True,exist_ok=True)
    panel=root/"long_game_benchmark/panel.parquet";points=root/"recency_research/point_forecasts.parquet"
    d=pd.read_parquet(panel);p=pd.read_parquet(points);validate(d)
    configure_cache(Path(".nfl_cache"))
    bs=[];ts=[];audits=[];clock_audits=[];clock_details=[];source=[]
    for yr,g in d.groupby("season",sort=True):
        raw=nfl.load_pbp([int(yr)]).select(COLS).to_pandas()
        b,t,a,ca,cd=reconstruct(raw,g);bs.append(b);ts.append(t);audits.append(a);clock_audits.append(ca);clock_details.append(cd)
        source.append(dict(season=int(yr),games=len(g),blocks=len(b),prestart_scoring=int(a.prestart_scoring.sum()),zero_duration=int(a.zero_duration.sum()),missing_legal_snaps=int(a.missing_legal_snaps.sum()),clock_quarantined_halves=int(ca.clock_eligible.eq(0).sum()),clock_repair_counts={k:int(ca[k].sum()) for k in ["quarter_reversals","raw_missing","raw_out_of_quarter","raw_increases","quarter_fallback","clock_conflicts","interpolated","monotone_adjusted"]},max_monotone_shift=float(ca.max_monotone_shift.max())))
        # Keep per-season diagnostics even if a later season or the
        # evaluation fails. A failed job uploads these partial artifacts.
        checkpoints=out/"source_checkpoints";checkpoints.mkdir(exist_ok=True)
        ca.to_csv(checkpoints/f"clock_half_audit_{yr}.csv",index=False)
        cd.to_csv(checkpoints/f"clock_block_anomalies_{yr}.csv",index=False)
        (out/"source_progress.json").write_text(json.dumps(source,indent=2)+"\n")
        print("CLOCK_SOURCE",json.dumps(source[-1]),flush=True)
    b=pd.concat(bs,ignore_index=True);t=pd.concat(ts,ignore_index=True);audit=pd.concat(audits,ignore_index=True)
    b.to_parquet(out/"drive_blocks.parquet",index=False);t.to_parquet(out/"game_truth.parquet",index=False);audit.to_parquet(out/"block_audit.parquet",index=False)
    pd.concat(clock_audits,ignore_index=True).to_csv(out/"clock_half_audit.csv",index=False)
    pd.concat(clock_details,ignore_index=True).to_csv(out/"clock_block_anomalies.csv",index=False)
    reg,final,scripts,runtime=evaluate(d,p,b,t)
    for x in (reg,final):
        if x.duplicated(["game_id","model"]).any() or x.groupby(["season","model"]).game_id.size().unstack().nunique(axis=1).gt(1).any():raise ValueError("Unmatched forecasts")
    rr=matched_summary(reg,"empirical");fr=matched_summary(final,"empirical")
    rs=matched_summary(reg,"clock_only");fs=matched_summary(final,"clock_only")
    metrics=[]
    for window,z in (("2017_24",scripts.loc[scripts.season.between(2017,2024)]),("2025",scripts.loc[scripts.season.eq(2025)]),("2026",scripts.loc[scripts.season.eq(2026)])):
        for name,g in z.groupby("model"):
            metrics.append(dict(window=window,model=name,n=len(g),**{c:float(g[c].mean()) for c in g if c.endswith(("_pred","_actual","_mae")) or c=="truncated_mean"}))
    for name,x in (("regulation_scores",reg),("final_scores",final),("script_scores",scripts)):x.to_parquet(out/(name+".parquet"),index=False)
    report=dict(regulation=rr,final=fr,vs_clock_regulation=rs,vs_clock_final=fs,script=metrics,keys=aggregate_keys(reg),source=source,runtime=runtime,
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [panel,points,out/"drive_blocks.parquet"]},
        limitations=["Drive blocks are chronological legal-snap fixed-drive/team/half segments. Scoring events between starts assigned to previous block (prestart to first), not official drive attribution. Exact point ledger; zero-duration padded 1s, opening interval included, source anomalies audited. Game-clock fallback to quarter clock, bounded interpolation and monotonic correction; halves with reversed quarter labels, conflicting clocks, >2 missing clock starts or >30-second monotone correction excluded from transition pools only. All games retained for truth and scoring reconciliation. Repair thresholds are research assumptions, not verified official clock corrections.",
        "Clock advances by sampled block duration; if beyond half, no points and proportionally reduced snaps. Second half starts opposite initial receiving side, approximate rare exceptions. No explicit field position, timeouts, scoring-play clock, legal PAT/2pt choices, special-teams transition types, or possession-level OT.",
        "Clock-only vs clock+score state controls share prior three seasons and approximate anchor tilt; score state uses 25% broad fallback. 10k paths per game per model, deterministic seeds. Hybrid scores mix empirical and simulated supports, but script diagnostics only from raw clock paths.",
        "All historical periods examined previously; current corrected PBP not historical vintages. No player-level claims or production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CLOCK_REGULATION",json.dumps(rr),flush=True);print("CLOCK_FINAL",json.dumps(fr),flush=True);print("CLOCK_VS_STATE",json.dumps(fs),flush=True);print("CLOCK_SCRIPT",json.dumps(metrics),flush=True);print("CLOCK_KEYS",json.dumps(report["keys"]),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
