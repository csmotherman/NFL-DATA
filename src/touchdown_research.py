"""Prior-only touchdown count and scoring probability benchmark.
Reuse Phase25 usage forecasts; audit fresh TD fields against pinned counts.
No target actual opportunities enter forecasts. Separate passing TD credit
from rushing/receiving scores; do not sum all three as team touchdowns.
"""
from pathlib import Path
import json,time,hashlib,unittest
import numpy as np
import pandas as pd
from snapshot_loader import player_stats
from data_contract import normalize_teams
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from positional_efficiency import pos
from player_usage_research import ANON

KEY=["game_id","team","player_id"]
GROUP=["game_id","team"]
MARKETS={"attempts":"passing_tds","carries":"rushing_tds","targets":"receiving_tds"}
BASE="player_rate"
EPS=1e-8

def prepare(a,p,s,out=None):
    a=a.loc[~a.player_id.eq(ANON),KEY+["season","week","position","opponent","kickoff"]+list(MARKETS)].copy()
    p=normalize_teams(p)
    if "season_type" in p:p=p.loc[p.season_type.eq("REG")]
    p=p.loc[p.game_id.isin(s.game_id)&p.player_id.notna()&p.player_id.astype("string").str.strip().ne("").fillna(False)].copy()
    p["player_id"]=p.player_id.astype(str)
    cols=list(MARKETS)+list(MARKETS.values())
    if not set(KEY+cols)<=set(p):raise ValueError("Missing TD columns")
    p=p[KEY+cols]
    for c in cols:p[c]=pd.to_numeric(p[c],errors="coerce")
    z=a.merge(p,on=KEY,how="outer",suffixes=("","_new"),indicator=True,validate="one_to_one")
    if not z._merge.eq("both").all():raise ValueError("Source identity revision")
    exceptions=[];audit=[]
    for den,num in MARKETS.items():
        np.testing.assert_allclose(z[den],z[den+"_new"])
        invalid=z[num].isna()|~np.isfinite(z[num])|z[num].lt(0)|z[num].ne(np.rint(z[num]))
        over=z[num].gt(z[den])
        bad=z.loc[invalid|over,KEY+["season","week","position",den,num]].copy()
        bad["metric"]=num;bad["invalid_count"]=invalid.loc[bad.index];bad["exceeds_opportunities"]=over.loc[bad.index]
        exceptions.append(bad)
        audit.append(dict(metric=num,invalid_counts=int(invalid.sum()),exceeds_opportunities=int(over.sum()),
            zero_exposure_positive_td=int((z[den].eq(0)&z[num].gt(0)).sum()),td_in_over_rows=float(z.loc[over,num].sum())))
        z[num+"_rate_eligible"]=~invalid&~over&z[den].gt(0)
    if out is not None:
        pd.concat(exceptions,ignore_index=True).to_parquet(out/"td_source_exceptions.parquet",index=False)
        (out/"td_rate_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("TD_RATE_AUDIT",json.dumps(audit),flush=True)
    # Nonnegative integer TD counts are the observed scoring truth. A
    # count exceeding recorded opportunities is incompatible with a
    # per-opportunity rate, not proof the scoring credit is incorrect.
    # Keep it for evaluation and team anchors; exclude from rate fitting.
    if any(v["invalid_counts"] for v in audit):raise ValueError("Invalid touchdown counts; inspect td_source_exceptions")
    z["position"]=pos(z.position)
    return z.drop(columns=["_merge"]+[k+"_new" for k in MARKETS]).sort_values(["kickoff","game_id","team","player_id"])

def rate_table(a,key,den,num,w,prior,mass):
    z=pd.DataFrame({"key":a[key].to_numpy(),"num":w*a[num].to_numpy(),"den":w*a[den].to_numpy()}).groupby("key").sum()
    return (z.num+mass*prior)/(z.den+mass)

def normalise_group(b,v,target):
    v=np.maximum(np.asarray(v,float),0.)
    total=pd.Series(v,index=b.index).groupby([b[k] for k in GROUP]).transform("sum").to_numpy()
    fallback=b["usage_share"].to_numpy()
    return np.where(total>EPS,v/np.maximum(total,EPS),fallback)*target

def evaluate(p,u,s):
    u=u.merge(s[["game_id","home_team","away_team"]],on="game_id",validate="many_to_one")
    u["opponent"]=np.where(u.team.eq(u.home_team),u.away_team,u.home_team)
    rows=[];audit=[]
    for (yr,wk),q in u.groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Leakage")
        h=p.loc[p.game_id.isin(ids)].copy()
        games=h[["game_id","team","kickoff"]].drop_duplicates().sort_values(["kickoff","game_id"])
        games["age"]=games.groupby("team").cumcount(ascending=False)
        h=h.merge(games[["game_id","team","age"]],on=["game_id","team"],validate="many_to_one")
        last=h.drop_duplicates("player_id",keep="last").set_index("player_id").position
        for den,num in MARKETS.items():
            b=q.loc[q.metric.eq(den)].copy()
            b["position"]=b.player_id.map(last).fillna("OTHER")
            b["usage_share"]=b.redistribute
            # Scoring truth, including unexpected player scoring in OTHER.
            target=p.loc[p.game_id.isin(b.game_id),KEY+[den,num]]
            b=b.merge(target,on=KEY,how="left",validate="one_to_one")
            known=b.unseen.eq(0)
            np.testing.assert_allclose(b.loc[known,den].fillna(0),b.loc[known,"actual"])
            b["actual_td"]=b[num].fillna(0)
            t=target.groupby(GROUP)[num].sum()
            known_td=b.loc[known].groupby(GROUP).actual_td.sum()
            other=(t-known_td.reindex(t.index,fill_value=0)).rename("other_td")
            b=b.merge(other.reset_index(),on=GROUP,validate="many_to_one")
            b.loc[~b.unseen.eq(0),"actual_td"]=b.loc[b.unseen.eq(1),"other_td"]
            if (b.actual_td<0).any():raise ValueError("Negative residual")
            np.testing.assert_allclose(b.groupby(GROUP).actual_td.sum().sort_index(),t.sort_index())
            a=h.loc[h[num+"_rate_eligible"]].copy()
            w=np.exp2(-a.age.to_numpy(float)/6)
            lg=float(np.sum(w*a[num])/np.sum(w*a[den]))
            # Player form with prior position-specific rate, 30 prior
            # opportunities of shrinkage. Defense deviation by position.
            rates=np.full(len(b),lg);adj=np.full(len(b),lg)
            for role,k in b.groupby("position",sort=False).groups.items():
                aa=a.loc[a.position.eq(role)]
                if len(aa)<30:aa=a
                ww=np.exp2(-aa.age.to_numpy(float)/6)
                mu=float((np.sum(ww*aa[num])+30*lg)/(np.sum(ww*aa[den])+30))
                player=rate_table(aa,"player_id",den,num,ww,mu,30.)
                defense=rate_table(aa,"opponent",den,num,ww,mu,100.)
                # Opponent residual relative to historically expected player
                # rate, not a causal or fully recursive positional estimate.
                expected=aa.player_id.map(player).fillna(mu).to_numpy()
                rr=pd.DataFrame({"opp":aa.opponent.to_numpy(),"num":ww*(aa[num].to_numpy()-expected*aa[den].to_numpy()),"den":ww*aa[den].to_numpy()}).groupby("opp").sum()
                residual=rr.num/(rr.den+100.)
                loc=b.index.get_indexer(k)
                rates[loc]=b.loc[k,"player_id"].map(player).fillna(mu)
                adj[loc]=rates[loc]+b.loc[k,"opponent"].map(residual).fillna(0)
            rates=np.clip(rates,0,1);adj=np.clip(adj,0,1)
            usage=b.usage_share.to_numpy()*b.team_total_pred.to_numpy()
            unadjusted=b.share.to_numpy()*b.team_total_pred.to_numpy()
            # Team passing and receiving TDs should match in the source;
            # use common passing TD forecast for both credit types.
            team_num="passing_tds" if den=="targets" else num
            team_hist=h.groupby(["game_id","team","opponent","age"],as_index=False)[team_num].sum()
            tw=np.exp2(-team_hist.age.to_numpy(float)/6)
            mean=float(np.average(team_hist[team_num],weights=tw))
            def team_avg(field):
                f=pd.DataFrame({"key":team_hist[field].to_numpy(),"num":tw*team_hist[team_num].to_numpy(),"den":tw}).groupby("key").sum()
                return (f.num+4*mean)/(f.den+4)
            total=.5*(b.team.map(team_avg("team")).fillna(mean).to_numpy()+b.opponent.map(team_avg("opponent")).fillna(mean).to_numpy())
            candidates={"league_rate":usage*lg,"player_rate":usage*rates,"player_rate_no_injury":unadjusted*rates,
                        "opponent_adjusted":usage*adj,"team_share":normalise_group(b,usage*rates,total),
                        "team_adjusted":normalise_group(b,usage*adj,total)}
            # A historical per-player TD/game baseline is not availability
            # aware unless explicitly OUT; zero those rows, no redistribution.
            hh=h.groupby("player_id",sort=False).tail(6)
            recent=hh.groupby("player_id")[num].mean()
            candidates["recent_td_per_game"]=np.where(b.out_flag,0,b.player_id.map(recent).fillna(0).to_numpy())
            for name,v in candidates.items():
                v=np.maximum(v,0.)
                if name in ("team_share","team_adjusted"):
                    test=b.assign(v=v,anchor=total).groupby(GROUP).agg(pred=("v","sum"),anchor=("anchor","first"))
                    np.testing.assert_allclose(test.pred,test.anchor,atol=1e-8)
                z=b[KEY+["season","week","position","unseen","actual_td","out_flag"]].copy()
                z["metric"]=num;z["model"]=name;z["expected_td"]=v
                z["any_td_prob"]=-np.expm1(-v);rows.append(z)
        if wk==1:print("TD_SEASON",json.dumps(dict(season=int(yr),prior_games=len(ids))),flush=True)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rows=[]
    for window,z in (("2019_24",x.loc[x.season.between(2019,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for metric,g in z.groupby("metric"):
            g=g.assign(mae=(g.expected_td-g.actual_td).abs(),sq=(g.expected_td-g.actual_td)**2,brier=(g.any_td_prob-g.actual_td.gt(0))**2,
              nll=g.expected_td-g.actual_td*np.log(np.maximum(g.expected_td,EPS)))
            for name,b in g.groupby("model"):
                k=b.loc[b.unseen.eq(0)]
                active=k.loc[k.expected_td.ge(.1)]
                rows.append(dict(window=window,metric=metric,model=name,n=len(k),mae=float(k.mae.mean()),rmse=float(np.sqrt(k.sq.mean())),brier=float(k.brier.mean()),poisson_loss=float(k.nll.mean()),
                    predicted=float(k.expected_td.mean()),actual=float(k.actual_td.mean()),team_l1=float(b.groupby(GROUP).mae.sum().mean()),
                    team_pred=float(b.groupby(GROUP).expected_td.sum().mean()),team_actual=float(b.groupby(GROUP).actual_td.sum().mean()),active_n=len(active),active_brier=float(active.brier.mean()) if len(active) else None))
    return rows

class Tests(unittest.TestCase):
    def test_receiving_credit_without_target(self):
        archive=pd.DataFrame(dict(game_id=["g","g"],team=["X","X"],player_id=["A","B"],season=[2020,2020],week=[1,1],position=["WR","WR"],opponent=["Y","Y"],kickoff=[pd.Timestamp("2020-09-01",tz="UTC")]*2,attempts=[0,0],carries=[0,0],targets=[0,2]))
        raw=archive[KEY+list(MARKETS)].copy()
        raw["passing_tds"]=0;raw["rushing_tds"]=0;raw["receiving_tds"]=[1,1]
        z=prepare(archive,raw,pd.DataFrame({"game_id":["g"]})).set_index("player_id")
        self.assertEqual(z.receiving_tds.sum(),2)
        self.assertFalse(bool(z.loc["A","receiving_tds_rate_eligible"]))
        self.assertTrue(bool(z.loc["B","receiving_tds_rate_eligible"]))
    def test_conserve(self):
        b=pd.DataFrame(dict(game_id=["g"]*3,team=["X"]*3,usage_share=[.5,.3,.2]))
        np.testing.assert_allclose(normalise_group(b,[2,1,1],np.full(3,2.)),[1,.5,.5])
        np.testing.assert_allclose(normalise_group(b,[0,0,0],np.full(3,2.)),[1,.6,.4])

def main():
    root=Path("reports");out=root/"touchdown_research";out.mkdir(parents=True,exist_ok=True)
    paths=[root/"player_usage_research/player_usage_source.parquet",root/"availability_audit/availability_predictions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    a,u,s=[pd.read_parquet(f) for f in paths];s=normalize_teams(s);s=s.loc[s.game_id.isin(a.game_id)].copy();s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    p=prepare(a,player_stats(sorted(s.season.unique().astype(int).tolist())).to_pandas(),s,out)
    totals=p.groupby(GROUP)[list(MARKETS.values())].sum()
    audit=dict(team_games=len(totals),passing_receiving_equal=int(totals.passing_tds.eq(totals.receiving_tds).sum()),absolute_difference=float((totals.passing_tds-totals.receiving_tds).abs().sum()))
    print("TD_SOURCE",json.dumps(audit),flush=True)
    p.to_parquet(out/"touchdown_source.parquet",index=False)
    tick=time.perf_counter();x=evaluate(p,u,s);x.to_parquet(out/"touchdown_predictions.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=audit,results=rows,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Prior-only weekly forecasts with Phase25 OUT overlay when timestamp qualifies; no injury adjustment 2025–26. Historical retrieved snapshots not verified point-in-time.",
       "Player opportunities include OT, and named candidate set excludes unanticipated players (residual retained for team totals). No player TDs assigned to invented identities.",
       "Expected counts and Poisson any-TD approximation; no joint score/path conservation or calibrated binary probabilities asserted. Passing and receiving credit share same team anchor but are not independent scoring events. Team anchors estimated from prior TD boxes, not game-score forecasts.",
       "Nonnegative integer TD counts that exceed recorded opportunities are retained as observed scoring truth, separately audited, and excluded from per-opportunity rate estimation. Cause of exceptions not inferred. Position-specific shrinkage and residual opponent adjustment approximate, not fully recursive or causal. Model-selected subsets differ, active Brier diagnostic not matched. No full PPR forecasts or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("TD_RESULTS",json.dumps(rows),flush=True)
    print("TD_RUNTIME",json.dumps({"seconds":report["seconds"],"games":int(x.game_id.nunique())}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
