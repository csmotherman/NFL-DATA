"""Prior-only player opportunity allocation with an explicit unknown-player bucket.

Weekly player box scores include overtime. No actual target-week participants,
injury reports or target totals enter deployable predictions. Actual totals are
used only in a separately labeled conditional allocation diagnostic.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from snapshot_loader import player_stats,team_stats
from data_contract import normalize_teams
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

MARKETS=["attempts","carries","targets"]
OTHER="__UNSEEN_OR_UNAVAILABLE__"
ANON="__SOURCE_UNKNOWN_ID__"
MODELS=["last_game","last3","last6","last8","decay2","decay4"]
KEY=["game_id","team"]
EPS=1e-12

def prepare(p,s,out=None):
    required=set(KEY+["player_id","season","week"]+MARKETS)
    if required-set(p):raise ValueError("Missing weekly player columns: "+str(sorted(required-set(p))))
    p=normalize_teams(p)
    if "season_type" in p:p=p.loc[p.season_type.eq("REG")]
    p=p.loc[p.game_id.isin(s.game_id)].copy()
    missing=p.player_id.isna()|p.player_id.astype("string").str.strip().eq("").fillna(False)
    badteam=p.team.isna()|p.team.astype("string").str.strip().eq("").fillna(False)
    if out is not None:
        p.loc[missing|badteam].to_parquet(out/"missing_source_keys.parquet",index=False)
    for k in MARKETS:
        p[k]=pd.to_numeric(p[k],errors="coerce")
    zero=p[MARKETS].notna().all(axis=1)&p[MARKETS].eq(0).all(axis=1)
    print("PLAYER_USAGE_KEY_AUDIT",json.dumps(dict(rows=len(p),missing_player=int(missing.sum()),missing_team=int(badteam.sum()),
        missing_team_zero=int((badteam&zero).sum()),missing_team_unresolved=int((badteam&~zero).sum()),
        anonymous_counts={k:float(p.loc[missing&~badteam,k].sum()) for k in MARKETS})),flush=True)
    if (badteam&~zero).any():raise ValueError("Missing team with nonzero or unknown usage; see missing_source_keys")
    p=p.loc[~badteam].copy();missing=missing.loc[p.index]
    p["player_id"]=p.player_id.astype("string")
    if p.player_id.isin([OTHER,ANON]).any():raise ValueError("Reserved player key")
    p.loc[missing,"player_id"]=ANON
    p["player_id"]=p.player_id.astype(str)
    if p.loc[~missing].duplicated(KEY+["player_id"]).any():raise ValueError("Duplicate identified player-game-team")
    p["position"]=p.get("position",pd.Series("UNK",index=p.index)).fillna("UNK").astype(str)
    for k in MARKETS:
        p[k]=pd.to_numeric(p[k],errors="coerce")
        if p[k].isna().any() or (p[k]<0).any() or not np.allclose(p[k],np.rint(p[k])):raise ValueError("Invalid usage count: "+k)
    p=p.merge(s[["game_id","home_team","away_team","kickoff","season","week"]],on="game_id",suffixes=("","_schedule"),validate="many_to_one")
    if not (p.team.eq(p.home_team)|p.team.eq(p.away_team)).all():raise ValueError("Team mismatch")
    if not (p.season.eq(p.season_schedule)&p.week.eq(p.week_schedule)).all():raise ValueError("Week mismatch")
    p["opponent"]=np.where(p.team.eq(p.home_team),p.away_team,p.home_team)
    # Anonymous rows form a team-game residual, not an athlete.
    anonymous=p.loc[p.player_id.eq(ANON)]
    if len(anonymous):
        sums=anonymous.groupby(KEY,as_index=False)[MARKETS].sum()
        meta=anonymous.drop(columns=MARKETS).drop_duplicates(KEY)
        p=pd.concat([p.loc[~p.player_id.eq(ANON)],meta.merge(sums,on=KEY,validate="one_to_one")],ignore_index=True)
    if p.duplicated(KEY+["player_id"]).any():raise ValueError("Duplicate player-game-team after anonymous aggregation")
    return p.sort_values(["kickoff","game_id","team","player_id"])

def audit_source(p,t,s):
    expected=pd.concat([s[["game_id","home_team"]].rename(columns={"home_team":"team"}),s[["game_id","away_team"]].rename(columns={"away_team":"team"})])
    sums=p.groupby(KEY,as_index=False)[MARKETS].sum()
    if len(sums)!=len(expected) or not expected.merge(sums,on=KEY,how="left",validate="one_to_one")[MARKETS].notna().all().all():
        raise ValueError("Missing team/player box coverage")
    t=normalize_teams(t)
    t=t.loc[t.game_id.isin(s.game_id)].copy()
    if t.duplicated(KEY).any():raise ValueError("Duplicate team boxes")
    keep=[k for k in MARKETS if k in t]
    if not {"attempts","carries"}<=set(keep):raise ValueError("Missing team count controls")
    j=sums.merge(t[KEY+keep],on=KEY,how="left",suffixes=("","_official"),validate="one_to_one")
    report=[]
    for k in MARKETS:
        if k not in keep:
            report.append(dict(metric=k,source="player-recorded only",teams=len(j),matched=None,unknown=None,absolute_difference=None));continue
        y=pd.to_numeric(j[k+"_official"],errors="coerce")
        if y.isna().any():raise ValueError("Missing official team count "+k)
        delta=j[k]-y
        report.append(dict(metric=k,source="player sum vs team box",teams=len(j),matched=int(delta.eq(0).sum()),unknown=0,absolute_difference=float(delta.abs().sum())))
    return sums,report

def weights(n,model):
    age=np.arange(n-1,-1,-1)
    if model in ("last_game","last3","last6","last8"):
        w=(age<{"last_game":1,"last3":3,"last6":6,"last8":8}[model]).astype(float)
    else:w=2.**(-age/float(model[-1]))
    # Tiny support mixture: every prior observed opportunity remains possible.
    return .98*w/w.sum()+.02*np.ones(n)/n

def player_shares(history,market,latest_team,team):
    games=history.game_id.drop_duplicates().tolist()[-8:]
    if not games:return [],{}
    h=history.loc[history.game_id.isin(games)]
    table=h.pivot(index="player_id",columns="game_id",values=market).reindex(columns=games).fillna(0)
    # A known trade from already released statistics excludes the old team.
    table=table.loc[[pid!=ANON and latest_team.get(pid)==team for pid in table.index]]
    table=table.loc[table.sum(axis=1)>0]
    candidates=table.index.tolist()
    if not candidates:return [],{}
    total=history.loc[history.game_id.isin(games)].groupby("game_id")[market].sum().reindex(games).to_numpy(float)
    share=table.to_numpy(float)/np.maximum(total,1)
    result={}
    for model in MODELS:
        v=share@weights(len(games),model)
        result[model]=v/v.sum() if v.sum()>0 else np.ones(len(v))/len(v)
    return candidates,result

def team_totals(h,team,opp,market):
    lg=float(h[market].mean())
    o=h.loc[h.team.eq(team),market].tail(8)
    d=h.loc[h.opponent.eq(opp),market].tail(8)
    return float(.5*((o.sum()+4*lg)/(len(o)+4)+(d.sum()+4*lg)/(len(d)+4)))

def reserve(prior,market):
    # Historical out-of-sample missed opportunity mass, not target-week lineup.
    # Warmup estimate uses past weeks only. Beta-style smoothing avoids zeros.
    x=prior.get(market,[0.,0.])
    return float((x[0]+1)/(x[1]+20))

def actual_vector(actual,market,candidates):
    x=actual.set_index("player_id")[market]
    values=x.reindex(candidates,fill_value=0).to_numpy(float)
    return np.r_[values,float(x.sum()-values.sum())]

def allocate(v,unknown,total):
    if len(v)==0:return np.array([total],float)
    return np.r_[(1-unknown)*v,unknown]*total

def evaluate(p,s,totals,out):
    hist_totals=totals.merge(p[KEY+["opponent","kickoff"]].drop_duplicates(KEY),on=KEY,validate="one_to_one").sort_values(["kickoff","game_id","team"])
    by_game={k:g for k,g in p.groupby(KEY,sort=False)}
    rows=[];audit=[];prior={k:[0.,0.] for k in MARKETS}
    for (yr,wk),q in s.loc[s.season.ge(2017)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Target game in training history")
        h=p.loc[p.game_id.isin(ids)]
        if h.empty:raise ValueError("Empty prior history")
        ht=hist_totals.loc[hist_totals.game_id.isin(ids)]
        latest=h.drop_duplicates("player_id",keep="last").set_index("player_id").team.to_dict()
        by_team={k:g for k,g in h.groupby("team",sort=False)}
        prior={k:[0.,0.] for k in MARKETS}
        for old in audit:
            if old["game_id"] in ids:
                prior[old["metric"]][0]+=old["unknown_actual"]
                prior[old["metric"]][1]+=old["actual"]
        for r in q.itertuples(index=False):
            for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
                a=by_game[(r.game_id,team)]
                hist=by_team.get(team,h.iloc[:0])
                for market in MARKETS:
                    candidates,shares=player_shares(hist,market,latest,team)
                    truth=actual_vector(a,market,candidates)
                    total=float(truth.sum());miss=float(truth[-1]);est=team_totals(ht,team,opp,market)
                    u=reserve(prior,market)
                    audit.append(dict(game_id=r.game_id,team=team,season=int(yr),week=int(wk),metric=market,candidates=len(candidates),actual=total,unknown_actual=miss,unknown_pred_share=u,total_pred=est))
                    if yr<2018:continue
                    labels=candidates+[OTHER]
                    actual_ids=set(a.loc[a[market]>0,"player_id"])
                    for model in MODELS:
                        v=shares.get(model,np.array([]))
                        prob=allocate(v,u,1.)
                        pred=prob*est;oracle=prob*total
                        np.testing.assert_allclose(pred.sum(),est)
                        np.testing.assert_allclose(prob.sum(),1.)
                        for i,pid in enumerate(labels):
                            rows.append(dict(game_id=r.game_id,team=team,season=int(yr),week=int(wk),metric=market,model=model,player_id=pid,
                                actual=float(truth[i]),pred=float(pred[i]),oracle=float(oracle[i]),share=float(prob[i]),actual_total=total,team_total_pred=est,
                                unseen=int(pid==OTHER),zero_usage=int(pid!=OTHER and pid not in actual_ids)))
        if yr>=2018 and wk==1:print("PLAYER_USAGE_SEASON",json.dumps(dict(season=int(yr),prior_games=len(ids))),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audit)

def summarize(x,a):
    out=[]
    for window,z in (("2018_24",x.loc[x.season.between(2018,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for (market,name),g in z.groupby(["metric","model"]):
            known=g.loc[g.unseen.eq(0)]
            groups=g.groupby(KEY)
            errors=(g.pred-g.actual).abs()
            # Cross entropy is event-weighted, so each team opportunity has
            # equal importance. No undefined actual shares when total is zero.
            loss=float(-(g.actual*np.log(np.maximum(g.share,EPS))).sum()/max(g.actual.sum(),1))
            j=g.assign(abs_error=errors).groupby(KEY).abs_error.sum()
            o=g.assign(abs_error=(g.oracle-g.actual).abs()).groupby(KEY).abs_error.sum()
            out.append(dict(window=window,metric=market,model=name,team_games=len(j),known_rows=len(known),team_l1=float(j.mean()),
                conditional_team_l1=float(o.mean()),known_mae=float((known.pred-known.actual).abs().mean()) if len(known) else None,
                cross_entropy=loss,unknown_actual_share=float(g.loc[g.unseen.eq(1),"actual"].sum()/max(g.actual.sum(),1)),
                unknown_pred_share=float(g.loc[g.unseen.eq(1),"pred"].sum()/max(g.pred.sum(),1)),
                zero_usage_rows=int(known.zero_usage.sum())))
    # Paired week-cluster uncertainty on L1 team error, fixed last6 baseline.
    pairs=[]
    for window,z in (("2018_24",x.loc[x.season.between(2018,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        g=z.assign(loss=(z.pred-z.actual).abs()).groupby(KEY+["season","week","metric","model"],as_index=False).loss.sum()
        for metric,m in g.groupby("metric"):
            b=m.loc[m.model.eq("last6"),KEY+["loss"]].rename(columns={"loss":"base"})
            for name,h in m.groupby("model"):
                j=h.merge(b,on=KEY,validate="one_to_one");j["delta"]=j.loss-j.base
                c=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                pairs.append(dict(window=window,metric=metric,model=name,n=len(j),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return out,pairs

class Tests(unittest.TestCase):
    def test_unknown_and_zero(self):
        a=pd.DataFrame({"player_id":["A","B"],"targets":[4,6]})
        np.testing.assert_allclose(actual_vector(a,"targets",["A","C"]),[4,0,6])
        np.testing.assert_allclose(allocate(np.array([.8,.2]),.1,20),[14.4,3.6,2])
    def test_anonymous(self):
        schedule=pd.DataFrame(dict(game_id=["g"],home_team=["X"],away_team=["Y"],season=[2020],week=[1],kickoff=[pd.Timestamp("2020-09-01",tz="UTC")]))
        raw=pd.DataFrame(dict(game_id=["g"]*3,team=["X"]*3,player_id=["A",None,None],season=[2020]*3,week=[1]*3,attempts=[0,0,0],carries=[0,0,0],targets=[4,2,3]))
        p=prepare(raw,schedule)
        self.assertEqual(len(p),2)
        self.assertEqual(p.loc[p.player_id.eq(ANON),"targets"].iloc[0],5)
        c,v=player_shares(p,"targets",{"A":"X",ANON:"X"},"X")
        self.assertEqual(c,["A"]);np.testing.assert_allclose(actual_vector(p,"targets",c),[4,5])
    def test_weights(self):
        for m in MODELS:self.assertAlmostEqual(weights(8,m).sum(),1.)
    def test_trade(self):
        h=pd.DataFrame({"game_id":["g","g"],"player_id":["A","B"],"targets":[4,6]})
        c,v=player_shares(h,"targets",{"A":"Y","B":"X"},"X")
        self.assertEqual(c,["B"]);np.testing.assert_allclose(v["last6"],[1.])

def main():
    root=Path("reports");out=root/"player_usage_research";out.mkdir(parents=True,exist_ok=True)
    src=root/"feature_family_ablation/retrieved_schedule.parquet"
    s=normalize_teams(pd.read_parquet(src))
    s=s.loc[s.season.ge(2016)&(s.season.lt(2026)|s.week.lt(15))].copy()
    s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    years=sorted(s.season.unique().astype(int).tolist())
    p=prepare(player_stats(years).to_pandas(),s,out)
    t=team_stats(years).to_pandas()
    sums,source=audit_source(p,t,s)
    p[KEY+["player_id","position","season","week","opponent","kickoff"]+MARKETS].to_parquet(out/"player_usage_source.parquet",index=False)
    print("PLAYER_USAGE_SOURCE",json.dumps(source),flush=True)
    tick=time.perf_counter();x,a=evaluate(p,s,sums,out)
    x.to_parquet(out/"player_usage_predictions.parquet",index=False);a.to_parquet(out/"candidate_coverage.parquet",index=False)
    rows,pairs=summarize(x,a);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(pairs).to_csv(out/"paired.csv",index=False)
    report=dict(source=source,results=rows,paired=pairs,seconds=time.perf_counter()-tick,schedule_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        limitations=["Weekly player-recorded attempts/carries/targets (including OT), not Phase20 regulation dropbacks/designed rushes. Team-box reconciliation audited; targets may lack independent team control.",
        "Candidate roster inferred only from prior eight team games with prior observed usage; known moves excluded using released boxes. No verified pregame depth chart, inactive list or injury history. Unknown players retained as a single residual bucket, not predicted individually.",
        "Unknown reserve based on earlier released candidate misses, shared across variants. Player rows include zero-usage candidates; conditional oracle uses actual team total only as diagnostic. Not an individual fantasy PPR forecast or production change.",
        "2017 warmup; 2018-26 retrospective weekly testing, no prospective holdout. Source historical snapshots as retrieved, not proven point-in-time vintages."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PLAYER_USAGE_RESULTS",json.dumps(rows),flush=True)
    print("PLAYER_USAGE_PAIRS",json.dumps(pairs),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
