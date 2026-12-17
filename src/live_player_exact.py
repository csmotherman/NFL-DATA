"""Fresh prospective component PPR shadow, prior-only inputs.
Reconstruct selected usage, efficiency and touchdown algorithms without
inventing target-game player rows. Availability remains unverified.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
from player_usage_research import prepare,audit_source,player_shares,team_totals,reserve,allocate,OTHER,MARKETS,MODELS
from adaptive_player_usage import prepare as adapt_prepare,fit_predict,normalize
from positional_efficiency import prepare as eff_prepare,SPECS,ridge,pos
from touchdown_research import prepare as td_prepare,rate_table,normalise_group
from ppr_research import truth_panel,history_features,ROLES,RATE,TD
from team_play_policy_research import release_history
from chronology_audit import kickoff_utc
from data_contract import normalize_teams

KEY=["game_id","team","player_id"]
GROUP=["game_id","team","metric"]
SELECT={"attempts":"last_game","carries":"recent_blend","targets":"boost"}
EFF={"pass_yards":(10,2,["player_id","team","opponent"]),
     "completions":(6,2,["player_id","team","opponent"]),
     "rush_yards":(10,10,["player_id","team","opponent"]),
     "rec_yards":(10,2,["player_id"]),"receptions":(10,2,["player_id"])}

def usage_inputs(p,totals,target,old_usage,coverage=None):
    ht=totals.merge(p[["game_id","team","opponent","kickoff"]].drop_duplicates(["game_id","team"]),on=["game_id","team"],validate="one_to_one").sort_values(["kickoff","game_id","team"])
    latest=p.drop_duplicates("player_id",keep="last").set_index("player_id").team.to_dict()
    past=old_usage.loc[old_usage.model.eq("last6")&old_usage.game_id.isin(p.game_id)]
    prior={}
    for k,g in past.groupby("metric"):
        prior[k]=[float(g.loc[g.unseen.eq(1),"actual"].sum()),float(g.actual.sum())]
    if coverage is not None:
        # Phase21 coverage includes the 2017 warmup, unlike archived
        # published usage forecasts. Preserve exact released missed mass.
        prior={k:[float(g.unknown_actual.sum()),float(g.actual.sum())]
            for k,g in coverage.loc[coverage.game_id.isin(p.game_id)].groupby("metric")}
    if set(prior)!=set(MARKETS):raise ValueError("Missing historical reserve support")
    rows=[]
    for r in target.itertuples(index=False):
        for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
            h=p.loc[p.team.eq(team)]
            for k in MARKETS:
                ids,shares=player_shares(h,k,latest,team)
                total=team_totals(ht,team,opp,k);u=reserve(prior,k)
                for name in MODELS:
                    v=allocate(shares.get(name,np.array([])),u,1.)
                    for pid,w in zip(ids+[OTHER],v):
                        rows.append(dict(game_id=r.game_id,team=team,player_id=pid,metric=k,season=int(r.season),week=int(r.week),
                            model=name,share=float(w),team_total_pred=total,unseen=int(pid==OTHER),
                            actual=0.,actual_total=0.,zero_usage=0))
    # Placeholder truth is required by the archival feature formatter only;
    # its output actual/actual_total/zero_usage are never model features.
    return adapt_prepare(pd.DataFrame(rows))

def opportunities(q,h):
    result=[]
    for market,b in q.groupby("metric"):
        b=b.copy()
        if market=="attempts":w=b.last_game.to_numpy()
        elif market=="carries":w=.75*b.last_game.to_numpy()+.25*b.decay2.to_numpy()
        else:
            a=h.loc[h.metric.eq(market)]
            if len(a)<300:raise ValueError("Insufficient target training")
            w=normalize(b,fit_predict(a,b,"boost"))
        b["share"]=w;b["redistribute"]=w;b["out_flag"]=False
        b["pred"]=w*b.team_total_pred
        np.testing.assert_allclose(b.groupby(GROUP).share.sum(),1.,atol=1e-8)
        result.append(b[KEY+["metric","season","week","unseen","team_total_pred","share","redistribute","out_flag","pred"]])
    return pd.concat(result,ignore_index=True)

def aged(h):
    a=h[["game_id","team","kickoff"]].drop_duplicates().sort_values(["kickoff","game_id"])
    a["age"]=a.groupby("team").cumcount(ascending=False)
    return h.merge(a[["game_id","team","age"]],on=["game_id","team"],validate="many_to_one")

def efficiency(h,u):
    h=aged(h);last=h.drop_duplicates("player_id",keep="last").set_index("player_id").position
    rows=[]
    for name,(market,num,bounds) in SPECS.items():
        half,pen,fields=EFF[name]
        q=u.loc[u.metric.eq(market)&u.unseen.eq(0)].copy()
        q["position"]=q.player_id.map(last).fillna("OTHER")
        for role,b in q.groupby("position"):
            a=h.loc[h.position.eq(role)&h[market].gt(0)&h[num].notna()]
            if len(a)<60:a=h.loc[h[market].gt(0)&h[num].notna()]
            den=a[market].to_numpy(float);y=a[num].to_numpy(float)/den
            v=ridge(a,b,y,den*np.exp2(-a.age.to_numpy(float)/half),fields,pen)
            if bounds is not None:v=np.clip(v,*bounds)
            z=b[KEY+["position","pred"]].copy();z["metric"]=name;z["rate"]=v;z["forecast"]=v*z.pred;rows.append(z)
    return pd.concat(rows,ignore_index=True)

def touchdowns(h,u):
    h=aged(h);last=h.drop_duplicates("player_id",keep="last").set_index("player_id").position
    rows=[]
    for den,num in (("attempts","passing_tds"),("carries","rushing_tds"),("targets","receiving_tds")):
        b=u.loc[u.metric.eq(den)].copy().reset_index(drop=True)
        b["position"]=b.player_id.map(last).fillna("OTHER");b["usage_share"]=b.redistribute
        a=h.loc[h[num+"_rate_eligible"]].copy()
        w=np.exp2(-a.age.to_numpy(float)/6)
        lg=float(np.sum(w*a[num])/np.sum(w*a[den]))
        rates=np.full(len(b),lg)
        for role,k in b.groupby("position").groups.items():
            aa=a.loc[a.position.eq(role)]
            if len(aa)<30:aa=a
            ww=np.exp2(-aa.age.to_numpy(float)/6)
            mu=float((np.sum(ww*aa[num])+30*lg)/(np.sum(ww*aa[den])+30))
            player=rate_table(aa,"player_id",den,num,ww,mu,30.)
            rates[b.index.get_indexer(k)]=b.loc[k,"player_id"].map(player).fillna(mu)
        rates=np.clip(rates,0,1)
        tn="passing_tds" if den=="targets" else num
        t=h.groupby(["game_id","team","opponent","age"],as_index=False)[tn].sum()
        tw=np.exp2(-t.age.to_numpy(float)/6);mean=float(np.average(t[tn],weights=tw))
        def avg(field):
            z=pd.DataFrame({"key":t[field],"num":tw*t[tn],"den":tw}).groupby("key").sum()
            return (z.num+4*mean)/(z.den+4)
        total=.5*(b.team.map(avg("team")).fillna(mean).to_numpy()+b.opponent.map(avg("opponent")).fillna(mean).to_numpy())
        v=normalise_group(b,b.pred.to_numpy()*rates,total)
        z=b[KEY+["season","week","unseen","out_flag"]].copy();z["metric"]=num;z["model"]="team_share";z["expected_td"]=v
        rows.append(z)
    return pd.concat(rows,ignore_index=True)

def point_forecast(p,u,e,t):
    pool=u.loc[u.unseen.eq(0),KEY+["season","week"]].drop_duplicates().copy()
    for name,(_,_,weight) in RATE.items():
        z=e.loc[e.metric.eq(name),KEY+["forecast"]].rename(columns={"forecast":name})
        z[name]*=weight;pool=pool.merge(z,on=KEY,how="left",validate="one_to_one")
    for name,weight in TD.items():
        z=t.loc[t.metric.eq(name)&t.unseen.eq(0),KEY+["expected_td"]].rename(columns={"expected_td":name})
        z[name]*=weight;pool=pool.merge(z,on=KEY,how="left",validate="one_to_one")
    cols=list(RATE)+list(TD);pool["component_core"]=pool[cols].fillna(0).sum(axis=1)
    b=history_features(p,pool)
    b=b.loc[b.prior_pos.isin(ROLES)].copy()
    b["component"]=b.component_core+b.residual_est
    b["blend75"]=.75*b.component+.25*b.decay3
    b["availability"]="UNVERIFIED"
    if not np.isfinite(b[["component","blend75"]].to_numpy()).all():raise ValueError("Nonfinite player forecast")
    return b


from ppr_distribution import prepare as distribution_prepare,weighted_quantile,Q,BINS

def attach_opponent(u,target):
    meta=pd.concat([target[["game_id","home_team","away_team"]].rename(columns={"home_team":"team","away_team":"opponent"}),
                    target[["game_id","away_team","home_team"]].rename(columns={"away_team":"team","home_team":"opponent"})],ignore_index=True)
    return u.merge(meta,on=["game_id","team"],validate="many_to_one")

def compare(now,old,keys,cols,label):
    z=now[keys+cols].merge(old[keys+cols],on=keys,how="outer",indicator=True,suffixes=("","_old"),validate="one_to_one")
    if not z._merge.eq("both").all():raise ValueError(label+" key mismatch "+str(z._merge.value_counts().to_dict()))
    err={}
    for k in cols:
        a=z[k].to_numpy(float);b=z[k+"_old"].to_numpy(float)
        err[k]=float(np.max(np.abs(a-b)))
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5,err_msg=label+" "+k)
    return dict(rows=len(z),max_abs_error=err)

def marginal_qb(b,history):
    p=history.loc[history.prior_pos.eq("QB")&~history.out_flag]
    if len(p)<100:raise ValueError("Insufficient QB history")
    residual=p.actual.to_numpy()-p.blend75.to_numpy()
    pb=np.digitize(p.blend75,BINS[1:-1]);rows=[]
    for r in b.loc[b.prior_pos.eq("QB")].itertuples(index=False):
        k=np.digitize(r.blend75,BINS[1:-1]);w=np.full(len(p),100./len(p))+(pb==k)
        v=r.blend75+weighted_quantile(residual,w)
        lo,med,hi=np.quantile(v,[.1,.5,.9])
        rows.append(dict(game_id=r.game_id,team=r.team,player_id=r.player_id,model="blend75_empirical_local",mean=float(v.mean()),p10=float(lo),p50=float(med),p90=float(hi),prob10=float((v>=10).mean()),prob20=float((v>=20).mean())))
    return pd.DataFrame(rows)

def infer(p,eh,th,ph,totals,target,old,coverage,archive):
    q=usage_inputs(p,totals,target,old,coverage)
    u=attach_opponent(opportunities(q,archive),target)
    e=efficiency(eh,u);t=touchdowns(th,u);b=point_forecast(ph,u,e,t)
    return q,u,e,t,b

class Tests(unittest.TestCase):
    def test_reserve(self):
        self.assertAlmostEqual(reserve({"attempts":[4.,80.]},"attempts"),.05)
    def test_compare(self):
        a=pd.DataFrame({"id":["a"],"v":[1.]})
        self.assertEqual(compare(a,a,["id"],["v"],"test")["rows"],1)

def main():
    root=Path("reports");out=root/"live_player_exact";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness";usage=root/"player_usage_research"
    paths=[ready/"report.json",ready/"retrieved_schedule.parquet",ready/"eligible_history.parquet",ready/"retrieved_player_stats.parquet",
        ready/"retrieved_team_stats.parquet",ready/"upcoming_games.csv",usage/"player_usage_predictions.parquet",usage/"candidate_coverage.parquet",
        usage/"player_usage_source.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
        root/"availability_audit/availability_predictions.parquet",root/"positional_efficiency/efficiency_source.parquet",
        root/"positional_efficiency/player_efficiency_predictions.parquet",root/"touchdown_research/touchdown_source.parquet",
        root/"touchdown_research/touchdown_predictions.parquet",root/"ppr_research/ppr_source.parquet",
        root/"ppr_research/ppr_predictions.parquet",root/"ppr_distribution/distribution_predictions.parquet",root/"live_score_shadow/report.json"]
    rd=json.loads(paths[0].read_text());score=json.loads(paths[-1].read_text())
    fresh,h,raw,team=[pd.read_parquet(f) for f in paths[1:5]]
    old,coverage,p,s,au,eh,ep,th,tp,ph,pp,dp=[pd.read_parquet(f) for f in paths[6:18]]
    s=s.loc[s.season.ge(2016)].copy();s["kickoff"]=kickoff_utc(s)
    yr,wk=int(rd["season"]),int(rd["week"])
    target=fresh.loc[fresh.game_id.isin(pd.read_csv(paths[5]).game_id)].copy()
    if not rd["source_ready"] or set(target.game_id)!={g["game_id"] for g in score["games"]}:raise ValueError("Readiness mismatch")
    if target.kickoff.le(pd.Timestamp.now(tz="UTC")).any():raise ValueError("Target kickoff passed")
    # Week 14 replay using exact historical source artifacts, no fresh revisions.
    rw=wk-1;fold=((rw-1)//4)*4+1
    replay=s.loc[s.season.eq(yr)&s.week.eq(rw)].copy()
    ids=set(release_history(s,yr,rw));fitids=set(release_history(s,yr,fold))
    hist=p.loc[p.game_id.isin(ids)].copy()
    archive=adapt_prepare(old.loc[old.game_id.isin(fitids)])
    q,u,e,t,b=infer(hist,eh.loc[eh.game_id.isin(ids)],th.loc[th.game_id.isin(ids)],ph.loc[ph.game_id.isin(ids)],
        hist.groupby(["game_id","team"],as_index=False)[MARKETS].sum(),replay,old,coverage,archive)
    replay_ids=set(replay.game_id)
    baseline=adapt_prepare(old.loc[old.game_id.isin(replay_ids)])
    checks={"raw_usage":compare(q,baseline,KEY+["metric"],MODELS+["team_total_pred"],"raw usage"),
      "selected_usage":compare(u,au.loc[au.game_id.isin(replay_ids)],KEY+["metric"],["share","redistribute","team_total_pred"],"selected usage")}
    em={"pass_yards":"recursive_half10_p2","completions":"recursive_half6_p2","rush_yards":"recursive_half10_p10","rec_yards":"player_ridge_half10_p2","receptions":"player_ridge_half10_p2"}
    er=pd.concat([ep.loc[ep.game_id.isin(replay_ids)&ep.metric.eq(k)&ep.model.eq(v)] for k,v in em.items()])
    checks["efficiency"]=compare(e,er,KEY+["metric"],["rate","forecast"],"efficiency")
    checks["td"]=compare(t,tp.loc[tp.game_id.isin(replay_ids)&tp.model.eq("team_share")],KEY+["metric"],["expected_td"],"TD")
    for name in ("component","blend75"):
        checks[name]=compare(b,pp.loc[pp.game_id.isin(replay_ids)&pp.model.eq(name)].rename(columns={"pred":name}),KEY,[name],name)
    mh=distribution_prepare(pp)
    qb=marginal_qb(b,mh.loc[mh.game_id.isin(ids)])
    checks["qb_marginal"]=compare(qb,dp.loc[dp.game_id.isin(replay_ids)&dp.prior_pos.eq("QB")&dp.anchor.eq("blend75")&dp.model.eq("empirical_local")],KEY,["mean","p10","p50","p90","prob10","prob20"],"QB distribution")
    print("PLAYER_EXACT_REPLAY",json.dumps(checks),flush=True)
    # Current slate: rebuild from fresh eligible history. Archived coverage
    # must cover every released game (no silent reserve approximation).
    if not set(h.game_id)<=set(coverage.game_id):raise ValueError("Missing released coverage for fresh games")
    hp=prepare(raw,h,out);totals,audit=audit_source(hp,team,h)
    if any((r["absolute_difference"] or 0)>0 for r in audit):raise ValueError("Usage reconciliation")
    fold=((wk-1)//4)*4+1;fitids=set(release_history(s,yr,fold))
    archive=adapt_prepare(old.loc[old.game_id.isin(fitids)])
    q,u,e,t,b=infer(hp,eff_prepare(hp,raw,h),td_prepare(hp,raw,h,out),truth_panel(hp,raw,h),totals,target,old,coverage,archive)
    qb=marginal_qb(b,mh.loc[mh.game_id.isin(h.game_id)])
    if target.kickoff.le(pd.Timestamp.now(tz="UTC")).any():raise ValueError("Target started during inference")
    for name,v in (("usage",u),("efficiency",e),("touchdowns",t),("ppr_points",b),("qb_distribution",qb)):
        v.to_parquet(out/(name+".parquet"),index=False)
    report=dict(mode="prospective_player_shadow_exact_replay",publication_allowed=False,season=yr,week=wk,
       games=int(b.game_id.nunique()),players=len(b),qb_distributions=len(qb),replay_week=rw,replay_checks=checks,
       generated_at=pd.Timestamp.now(tz="UTC").isoformat(),blockers=["Current lineup/injury status unverified","Live integrated paths not implemented"],
       sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("LIVE_PLAYER_EXACT",json.dumps({k:v for k,v in report.items() if k!="sha256"}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
