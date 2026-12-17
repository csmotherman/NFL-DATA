"""Paired completed-pass and rushing-yard credit simulation.
Phase30 conserved counts + Phase24 pregame efficiency + prior PBP yard marks.
Not clock/field-position simulated paths. Same pass event credits both actors.
"""
from pathlib import Path
import json,time,hashlib,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from conserved_player_counts import (prepare,team_setup,budget_paths,generate,allocate_td,crps,N,KEY,BUDGETS)
from player_usage_research import OTHER

RATE={"completions":("attempts","recursive_half6_p2"),"receptions":("targets","player_ridge_half10_p2"),
      "pass_yards":("attempts","recursive_half10_p2"),"rec_yards":("targets","player_ridge_half10_p2"),
      "rush_yards":("carries","recursive_half10_p10")}
METRICS={"completions":("attempts","completions"),"receptions":("targets","receptions"),
         "pass_yards":("attempts","passing_yards"),"rec_yards":("targets","receiving_yards"),"rush_yards":("carries","rushing_yards")}
MODELS=["matchup_marks","player_shifted_marks"]

def setup_rates(e):
    rows=[]
    for metric,(parent,model) in RATE.items():
        z=e.loc[e.metric.eq(metric)&e.model.eq(model),KEY+["rate"]].copy()
        if z.duplicated(KEY).any():raise ValueError("Duplicate efficiency rate")
        z["metric"]=metric;rows.append(z)
    return pd.concat(rows,ignore_index=True)

def rate_for(r,m,metric,default):
    parent=RATE[metric][0];a=m[parent]
    lookup=r.loc[r.metric.eq(metric)].set_index("player_id").rate
    v=a.player_id.map(lookup)
    if v.loc[~a.unseen.astype(bool)].isna().any():raise ValueError("Missing known rate "+metric)
    return v.fillna(default).to_numpy(float)

def mark_index(p):
    result={}
    for key,z in p.groupby(["kind","off_td"]):
        result[key]=(z.yards.to_numpy(int),
          {k:a.yards.to_numpy(int) for k,a in z.groupby("team")},
          {k:a.yards.to_numpy(int) for k,a in z.groupby("opponent_team")})
    return result

def pool(p,team,opp,kind,td):
    league,own,allowed=p[(kind,td)]
    return league,own.get(team,np.array([],int)),allowed.get(opp,np.array([],int))

def sample_marks(pools,n,rng):
    # Mixture weights shrink small matchup samples to league history.
    league,own,allowed=pools
    a=.375*len(own)/(len(own)+40);b=.375*len(allowed)/(len(allowed)+40)
    u=rng.random(n);y=rng.choice(league,n)
    for mask,v in ((u<a,own),((u>=a)&(u<a+b),allowed)):
        if mask.any():y[mask]=rng.choice(v,int(mask.sum()))
    return y

def pick(cap,ix,rng):
    c=np.cumsum(cap[ix],axis=1);u=rng.random(len(ix))*c[:,-1]
    k=np.minimum((c<=u[:,None]).sum(1),cap.shape[1]-1)
    if (cap[ix,k]<=0).any():raise ValueError("Empty event capacity")
    cap[ix,k]-=1
    return k

def paired_marks(pass_counts,rec_counts,pools,shift,rng,td):
    p=pass_counts.copy();r=rec_counts.copy()
    total=p.sum(1);np.testing.assert_array_equal(total,r.sum(1))
    py=np.zeros_like(p);ry=np.zeros_like(r)
    for k in range(int(total.max(initial=0))):
        ix=np.flatnonzero(total>k)
        j=pick(p,ix,rng);l=pick(r,ix,rng)
        y=sample_marks(pools,len(ix),rng)
        if not td:y=np.clip(np.rint(y+shift[l]),-99,99).astype(int)
        np.add.at(py,(ix,j),y);np.add.at(ry,(ix,l),y)
    np.testing.assert_array_equal(py.sum(1),ry.sum(1))
    if p.any() or r.any():raise ValueError("Unallocated completed pass")
    return py,ry

def rush_marks(count,pools,shift,rng,td):
    r=count.copy();y=np.zeros_like(r);total=r.sum(1)
    for k in range(int(total.max(initial=0))):
        ix=np.flatnonzero(total>k);j=pick(r,ix,rng)
        v=sample_marks(pools,len(ix),rng)
        if not td:v=np.clip(np.rint(v+shift[j]),-99,99).astype(int)
        np.add.at(y,(ix,j),v)
    if r.any():raise ValueError("Unallocated rush")
    return y

def simulate(d,m,r,marks,team,opp,rng,model):
    # TDs force completions; other target outcomes use receiver catch rates.
    rec_p=np.clip(rate_for(r,m,"receptions",.65),0,1)
    qb_p=np.clip(rate_for(r,m,"completions",.65),0,1)
    rec_td=d["receiving_tds"];pass_td=d["passing_tds"]
    rec=rec_td+rng.binomial(d["targets"]-rec_td,rec_p[None,:])
    comp=pass_td+allocate_td((rec-rec_td).sum(1),d["attempts"]-pass_td,qb_p,rng)
    np.testing.assert_array_equal(rec.sum(1),comp.sum(1))
    if (rec>d["targets"]).any() or (comp>d["attempts"]).any():raise ValueError("Completion capacity")
    p0=pool(marks,team,opp,"catch",False);p1=pool(marks,team,opp,"catch",True)
    r0=pool(marks,team,opp,"rush",False);r1=pool(marks,team,opp,"rush",True)
    rec_yd=rate_for(r,m,"rec_yards",float(np.mean(p0[0]))*.65)
    rush_yd=rate_for(r,m,"rush_yards",float(np.mean(r0[0])))
    # Shift only ordinary marks toward player forecast efficiency; cap
    # extrapolation, preserve integer signed yards and TD-specific marks.
    shift_rec=np.clip(rec_yd/np.maximum(rec_p,.15)-np.mean(p0[0]),-6,12) if model=="player_shifted_marks" else np.zeros(len(rec_p))
    shift_rush=np.clip(rush_yd-np.mean(r0[0]),-4,6) if model=="player_shifted_marks" else np.zeros(len(rush_yd))
    a,b=paired_marks(pass_td,rec_td,p1,shift_rec,rng,True)
    c,e=paired_marks(comp-pass_td,rec-rec_td,p0,shift_rec,rng,False)
    py=a+c;ry=b+e
    rush=rush_marks(d["rushing_tds"],r1,shift_rush,rng,True)+rush_marks(d["carries"]-d["rushing_tds"],r0,shift_rush,rng,False)
    np.testing.assert_array_equal(py.sum(1),ry.sum(1))
    return dict(completions=comp,receptions=rec,pass_yards=py,rec_yards=ry,rush_yards=rush)

def get_actual(p,m,metric):
    parent,col=METRICS[metric];a=m[parent]
    lookup=p.set_index("player_id")[col]
    y=a.player_id.map(lookup).fillna(0.).to_numpy(dtype=float,copy=True)
    unknown=a.unseen.to_numpy(bool)
    y[unknown]=float(p[col].sum()-y[~unknown].sum())
    return y

def mark_source(p):
    need=["game_id","team","opponent_team","event","yards","off_td"]
    if not set(need)<=set(p):raise ValueError("Missing PBP yard mark schema")
    p=p[need].copy();event=pd.to_numeric(p.event,errors="coerce").floordiv(2)
    p["kind"]=np.where(event.eq(1),"catch",np.where(event.isin([0,4]),"rush","other"))
    y=pd.to_numeric(p.yards,errors="coerce")
    p=p.loc[p.kind.ne("other")&y.between(-99,99)&y.eq(np.rint(y))&p.off_td.notna()].copy()
    p["yards"]=p.yards.astype(int);p["off_td"]=p.off_td.astype(bool)
    return p

def evaluate(a,wide,s,rates,truth,marks):
    rows=[];audit=[]
    groups={k:team_setup(g) for k,g in a.groupby(["game_id","side"],sort=False)}
    rate_groups={k:g for k,g in rates.groupby(["game_id","team"],sort=False)}
    actual_groups={k:g for k,g in truth.groupby(["game_id","team"],sort=False)}
    actual_cols=["actual_"+side+"_"+m for side in ("home","away") for m in BUDGETS]
    mean_cols=["mean_"+side+"_"+m for side in ("home","away") for m in BUDGETS]
    for (yr,wk),q in wide.loc[wide.season.ge(2020)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=wide.loc[wide.game_id.isin(ids)];prior=marks.loc[marks.game_id.isin(ids)]
        if len(h)<100 or prior.empty:raise ValueError("Insufficient prior data")
        errors=h[actual_cols].to_numpy(float)-h[mean_cols].to_numpy(float)
        index=mark_index(prior)
        for _,row in q.iterrows():
            gid=row.game_id;rng=np.random.default_rng(zlib.crc32(str(gid).encode()))
            budget,raw=budget_paths(row[mean_cols].to_numpy(float),errors,rng)
            for i,side in enumerate(("home","away")):
                m=groups[(gid,side)];other=groups[(gid,"away" if side=="home" else "home")]
                team=m["attempts"].team.iloc[0];opp=other["attempts"].team.iloc[0]
                r=rate_groups[(gid,team)];p=actual_groups[(gid,team)]
                d=generate(m,budget[:,i],rng,"conserved_dirichlet8")
                # Same counts and randomness across mark candidates.
                seed=int(rng.integers(2**32))
                for model in MODELS:
                    z=simulate(d,m,r,index,team,opp,np.random.default_rng(seed),model)
                    for metric,v in z.items():
                        parent=METRICS[metric][0];pmeta=m[parent]
                        if (v[:,pmeta.out_flag.to_numpy(bool)]!=0).any():raise ValueError("OUT credit")
                        y=get_actual(p,m,metric);known=~pmeta.unseen.to_numpy(bool)
                        c=crps(v,y);lo,hi=np.quantile(v,[.1,.9],axis=0)
                        rows.append(dict(game_id=gid,season=int(yr),week=int(wk),side=side,metric=metric,model=model,
                          known=int(known.sum()),crps_sum=float(c[known].sum()),mae_sum=float(np.abs(v.mean(0)-y)[known].sum()),
                          cover_sum=int(((y>=lo)&(y<=hi)&known).sum()),width_sum=float((hi-lo)[known].sum()),
                          team_crps=float(crps(v.sum(1)[:,None],np.array([y.sum()]))[0]),
                          actual_total=float(y.sum()),pred_total=float(v.sum(1).mean())))
                    audit.append(dict(game_id=gid,side=side,model=model,paths=N,completion_mismatch=int((z["completions"].sum(1)!=z["receptions"].sum(1)).sum()),
                     pass_yard_mismatch=int((z["pass_yards"].sum(1)!=z["rec_yards"].sum(1)).sum())))
        if wk==1:print("PAIRED_YARDS_SEASON",json.dumps(dict(season=int(yr),prior_marks=len(prior))),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audit)

def summarize(x):
    out=[]
    for window,z in (("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for (metric,model),g in z.groupby(["metric","model"]):
            n=int(g.known.sum())
            out.append(dict(window=window,metric=metric,model=model,n=n,team_games=len(g),
              crps=float(g.crps_sum.sum()/n),mae=float(g.mae_sum.sum()/n),coverage80=float(g.cover_sum.sum()/n),
              width80=float(g.width_sum.sum()/n),team_crps=float(g.team_crps.mean()),actual_total=float(g.actual_total.mean()),pred_total=float(g.pred_total.mean())))
    return out

class Tests(unittest.TestCase):
    def test_pair(self):
        p=np.array([[1,2],[0,1],[0,0]]);r=np.array([[2,1],[1,0],[0,0]])
        pools=(np.array([-2,5,20]),np.array([],int),np.array([],int))
        a,b=paired_marks(p,r,pools,np.array([0.,1.]),np.random.default_rng(42),False)
        np.testing.assert_array_equal(a.sum(1),b.sum(1))
        self.assertEqual(a[2].sum(),0)
    def test_actual_residual(self):
        p=pd.DataFrame({"player_id":["A","B","C"],"receiving_yards":[-3.,12.,8.]})
        m={"targets":pd.DataFrame({"player_id":["A","B","__OTHER__"],"unseen":[False,False,True]})}
        np.testing.assert_allclose(get_actual(p,m,"rec_yards"),[-3.,12.,8.])
        self.assertEqual(p.receiving_yards.sum(),17.)
    def test_marks(self):
        p=pd.DataFrame(dict(game_id=["g"]*4,team=["X"]*4,opponent_team=["Y"]*4,event=[2,8,0,6],yards=[5,3,-2,-8],off_td=[False]*4))
        self.assertEqual(mark_source(p).kind.tolist(),["catch","rush","rush"])

def main():
    root=Path("reports");out=root/"paired_yards";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"feature_family_ablation/retrieved_schedule.parquet",root/"positional_efficiency/player_efficiency_predictions.parquet",
      root/"positional_efficiency/efficiency_source.parquet",root/"play_outcome_research/observed_outcome_transitions.parquet"]
    u,t,s,e,p,m=[pd.read_parquet(f) for f in paths]
    s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    a,wide=prepare(u,t,s);rates=setup_rates(e);marks=mark_source(m)
    totals=p.groupby(["game_id","team"])[["passing_yards","receiving_yards","completions","receptions"]].sum()
    source=dict(team_games=len(totals),pass_rec_yard_equal=int(totals.passing_yards.eq(totals.receiving_yards).sum()),completion_reception_equal=int(totals.completions.eq(totals.receptions).sum()),marks=len(marks))
    mismatch=totals.loc[totals.passing_yards.ne(totals.receiving_yards)|totals.completions.ne(totals.receptions)].reset_index()
    mismatch["yard_difference"]=mismatch.passing_yards-mismatch.receiving_yards
    mismatch.to_csv(out/"source_credit_exceptions.csv",index=False)
    p.merge(mismatch[["game_id","team"]],on=["game_id","team"],how="inner",validate="many_to_one").to_parquet(out/"source_credit_exception_players.parquet",index=False)
    print("PAIRED_YARDS_SOURCE",json.dumps(source),flush=True)
    print("PAIRED_YARDS_SOURCE_EXCEPTIONS",mismatch.to_json(orient="records"),flush=True)
    tick=time.perf_counter();x,c=evaluate(a,wide,s,rates,p,marks)
    x.to_parquet(out/"scores.parquet",index=False);c.to_csv(out/"conservation.csv",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    audit=dict(team_model_paths=int(c.paths.sum()),completion_mismatch=int(c.completion_mismatch.sum()),pass_yard_mismatch=int(c.pass_yard_mismatch.sum()))
    report=dict(source=source,audit=audit,results=rows,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["2019 warmup,2020–26 retrospective prior-only weekly cutoffs. Phase30 conserved Dirichlet8 count budgets (not market-specific concentration selection). Phase24 catch/yard efficiency rates. Per-catch actual PBP yards mixture prior league, offense and opponent allowed, with fixed shrinkage; compare player-shifted nonTD marks. QB completions allocated with capacity and QB completion rate weights.",
       "Passing and receiving TDs force paired completed passes; every ordinary simulated pass event credits identical yards and one completion/reception to passer and receiver. Rush TDs and ordinary carries have separate prior PBP mark pools. Scrambles included, kneels/spikes not directly modeled; box counts include OT, donor PBP regulation only. Lateral/exceptional credit semantics not modeled. Actual source reconciliation reported, not silently modified.",
       "No field-position/clock constraint, offensive/defensive score ledger, turnovers, fumbles, two-point conversions or joint PPR validation. Unknown bucket included in team totals. Negative signed yards allowed. No prospective holdout or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PAIRED_YARDS_RESULTS",json.dumps(rows),flush=True);print("PAIRED_YARDS_AUDIT",json.dumps(audit),flush=True)
    print("PAIRED_YARDS_RUNTIME",json.dumps({"seconds":report["seconds"],"games":int(x.game_id.nunique())}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
