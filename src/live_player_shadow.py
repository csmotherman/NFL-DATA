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

def usage_inputs(p,totals,target,old_usage):
    ht=totals.merge(p[["game_id","team","opponent","kickoff"]].drop_duplicates(["game_id","team"]),on=["game_id","team"],validate="one_to_one").sort_values(["kickoff","game_id","team"])
    latest=p.drop_duplicates("player_id",keep="last").set_index("player_id").team.to_dict()
    past=old_usage.loc[old_usage.model.eq("last6")&old_usage.game_id.isin(p.game_id)]
    prior={}
    for k,g in past.groupby("metric"):
        prior[k]=[float(g.loc[g.unseen.eq(1),"actual"].sum()),float(g.actual.sum())]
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

class Tests(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(SELECT["targets"],"boost")
        self.assertEqual(EFF["rush_yards"][1],10)

def main():
    root=Path("reports");out=root/"live_player_shadow";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness"
    paths=[ready/"report.json",ready/"retrieved_schedule.parquet",ready/"eligible_history.parquet",ready/"retrieved_player_stats.parquet",
        ready/"retrieved_team_stats.parquet",ready/"upcoming_games.csv",root/"player_usage_research/player_usage_predictions.parquet",
        root/"feature_family_ablation/retrieved_schedule.parquet",root/"live_score_shadow/report.json"]
    rd=json.loads(paths[0].read_text());score=json.loads(paths[-1].read_text())
    if not rd["source_ready"]:raise ValueError("Core data gate failed")
    fresh,h,raw,team=[pd.read_parquet(f) for f in paths[1:5]]
    target=fresh.loc[fresh.game_id.isin(pd.read_csv(paths[5]).game_id)].copy()
    if set(target.game_id)!={g["game_id"] for g in score["games"]}:raise ValueError("Score slate mismatch")
    if target.kickoff.le(pd.Timestamp.now(tz="UTC")).any():raise ValueError("Target already started")
    old=pd.read_parquet(paths[6]);s=pd.read_parquet(paths[7]);s["kickoff"]=kickoff_utc(s)
    yr,wk=int(rd["season"]),int(rd["week"]);fold=((wk-1)//4)*4+1
    fitids=set(release_history(s,yr,fold))
    if fitids&set(target.game_id):raise ValueError("Training leakage")
    archive=adapt_prepare(old.loc[old.game_id.isin(fitids)])
    p=prepare(raw,h,out);totals,audit=audit_source(p,team,h)
    if any((r["absolute_difference"] or 0)>0 for r in audit):raise ValueError("Usage reconciliation")
    q=usage_inputs(p,totals,target,old)
    u=opportunities(q,archive)
    meta=pd.concat([target[["game_id","home_team"]].rename(columns={"home_team":"team"}).assign(opponent=target.away_team.to_numpy()),
                    target[["game_id","away_team"]].rename(columns={"away_team":"team"}).assign(opponent=target.home_team.to_numpy())],ignore_index=True)
    u=u.merge(meta,on=["game_id","team"],validate="many_to_one")
    e=efficiency(eff_prepare(p,raw,h),u);t=touchdowns(td_prepare(p,raw,h,out),u)
    b=point_forecast(truth_panel(p,raw,h),u,e,t)
    # Compare to exact historical replay in a later gate; current inference
    # uses same equations, but archived reserve warmup inputs differ.
    u.to_parquet(out/"usage.parquet",index=False);e.to_parquet(out/"efficiency.parquet",index=False)
    t.to_parquet(out/"touchdowns.parquet",index=False);b.to_parquet(out/"ppr_points.parquet",index=False)
    if target.kickoff.le(pd.Timestamp.now(tz="UTC")).any():raise ValueError("Target started during inference")
    summary=dict(mode="prospective_player_shadow_unverified",publication_allowed=False,season=yr,week=wk,games=int(b.game_id.nunique()),
        candidates=len(b),active_candidates=int(b.last6.ge(5).sum()),positions={str(k):int(v) for k,v in b.prior_pos.value_counts().items()},
        target_fit_fold=fold,training_rows=len(archive),generated_at=pd.Timestamp.now(tz="UTC").isoformat(),
        reserve_note="Archived last6 observed missed-mass proxy; exact historical reserve warmup not replayed.",
        blockers=["No verified current injury/active lineup status","Exact component historical replay not yet certified","Integrated live path simulation not implemented"],
        sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    (out/"report.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("LIVE_PLAYER_SHADOW",json.dumps({k:v for k,v in summary.items() if k!="sha256"}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
