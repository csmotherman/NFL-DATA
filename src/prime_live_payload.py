"""Assemble a website-ready prospective shadow slate from frozen outputs.

Attach observed roster and injury evidence without certifying active status.
Keep empirical game forecasts, point projections and joint regulation paths
separate. Do not publish to production or silently replace an unavailable player.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
from data_contract import normalize_teams

KEY=["game_id","team","player_id"]
SCHEMA="prime-matchup-shadow-v2"
WARNINGS=["Research shadow; not approved for publication or guaranteed lineup accuracy.",
 "Point projections are full-game component forecasts. QB ranges use standalone empirical full-game errors; other positions use integrated regulation paths. Joint scenario probabilities use regulation paths for every position.",
 "Roster and injury evidence was retrieved before kickoff but source publication timestamps are unavailable. No status is inferred from absence. Projections are not injury-adjusted.",
 "Unsupported scoring and fumble attribution remain; no overtime player simulation. No prospective accuracy measurement yet."]

def readjson(p):return json.loads(p.read_text())
def scalar(x):
    x=float(x)
    if not np.isfinite(x):raise ValueError("Nonfinite output")
    return x
def probability(x):
    x=scalar(x)
    if not -1e-9<=x<=1+1e-9:raise ValueError("Probability outside support")
    return min(1.,max(0.,x))
def values(x):
    return sorted({str(v).strip() for v in x.dropna() if str(v).strip()})
def lookup_evidence(roster,inj,yr,wk):
    def subset(a):
        a=normalize_teams(a.copy())
        need={"gsis_id","team","season","week"}
        if not need<=set(a):raise ValueError("Missing evidence keys")
        a=a.loc[pd.to_numeric(a.season,errors="coerce").eq(yr)&pd.to_numeric(a.week,errors="coerce").eq(wk)&a.gsis_id.notna()]
        return a.assign(gsis_id=a.gsis_id.astype(str))
    r=subset(roster);i=subset(inj)
    rd={k:v for k,v in r.groupby(["team","gsis_id"])}
    idict={k:v for k,v in i.groupby(["team","gsis_id"])}
    return rd,idict
def evidence(key,rd,idict):
    r=rd.get(key,pd.DataFrame());i=idict.get(key,pd.DataFrame())
    def get(a,k):return values(a[k]) if k in a else []
    status=get(r,"status");description=get(r,"status_description_abbr")
    report=get(i,"report_status");practice=get(i,"practice_status")
    names=get(r,"full_name")
    other=sorted({k[0] for k in rd if k[1]==key[1] and k[0]!=key[0]})
    flags=[]
    if r.empty:flags.append("CURRENT_WEEK_ROSTER_NOT_MATCHED")
    if other:flags.append("OTHER_TEAM_ROSTER_EVIDENCE")
    if len(status)>1 or len(report)>1:flags.append("CONFLICTING_SOURCE_VALUES")
    if any(v.upper() in ("OUT","DOUBTFUL") for v in report):flags.append("ADVERSE_GAME_STATUS_REPORTED")
    if not report:flags.append("NO_GAME_STATUS_REPORT")
    return dict(name=names[0] if len(names)==1 else None,roster_status=status,roster_description=description,
        injury_report_status=report,practice_status=practice,other_roster_teams=other,flags=flags,
        availability="UNVERIFIED",active_confirmed=False)
def index(a):
    if a.duplicated(KEY).any():raise ValueError("Duplicate candidate keys")
    return a.set_index(KEY)
def intervals(mean,lo,mid,hi,p10,p20,model,scope):
    mean,lo,mid,hi=map(scalar,(mean,lo,mid,hi))
    p10,p20=probability(p10),probability(p20)
    if not lo<=mid<=hi or p20>p10+1e-9:raise ValueError("Invalid range")
    return dict(model=model,scope=scope,mean=mean,p10=lo,p50=mid,p90=hi,prob_at_least_10=p10,prob_at_least_20=p20)
def weighted_summary(a,w):
    a=np.asarray(a,float);ix=np.argsort(a);c=np.cumsum(w[ix])
    q=[scalar(a[ix[min(np.searchsorted(c,v),len(ix)-1)]]) for v in (.1,.5,.9)]
    return dict(mean=scalar(w@a),p10=q[0],p50=q[1],p90=q[2])

def path_summary(path,game,rows):
    with np.load(path,allow_pickle=False) as z:
        w=z["weights"];sc=z["score"];fp=z["full_ppr"]
        if len(w)!=int(game.valid) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):raise ValueError("Path weights")
        if len(np.unique(z["path_index"]))!=len(w) or (z["path_index"]>=game.attempts).any():raise ValueError("Path indices")
        if (z["half"]>sc).any() or (sc<0).any():raise ValueError("Path score")
        ids=list(zip(z["candidate_teams"].tolist(),z["candidate_ids"].tolist()))
        if len(set(ids))!=len(ids) or set(ids)!=set(zip(rows.team,rows.player_id)):raise ValueError("Path candidate mismatch")
        ix={v:j for j,v in enumerate(ids)}
        summaries={}
        stat_names=z["stat_names"].tolist()
        # Publish only compact per-player stat summaries. The full weighted
        # path arrays remain in the restricted research artifact.
        for side,team in (("home",game.home_team),("away",game.away_team)):
            names=z[side+"_ids"].tolist();arr=z[side+"_stats"]
            if arr.shape!=(len(w),len(names),len(stat_names)):raise ValueError("Stat array dimensions")
            for j,pid in enumerate(names):
                k=(team,pid)
                if k not in ix:continue
                summaries[k]={name:weighted_summary(arr[:,j,k2],w) for k2,name in enumerate(stat_names)}
                summaries[k]["ppr"]=weighted_summary(fp[:,ix[k]],w)
        if set(summaries)!=set(ids):raise ValueError("Missing player stat paths")
        m=sc[:,0]-sc[:,1]
        return summaries,dict(model="phase36_integrated",scope="regulation_only",attempts=int(game.attempts),valid=int(game.valid),
            effective_paths=scalar(game.effective_paths),home_score=weighted_summary(sc[:,0],w),away_score=weighted_summary(sc[:,1],w),
            home_halftime=weighted_summary(z["half"][:,0],w),away_halftime=weighted_summary(z["half"][:,1],w),
            margin=weighted_summary(m,w),total=weighted_summary(sc.sum(1),w),home_win=probability(w[m>0].sum()),tie=probability(w[m==0].sum()),
            away_win=probability(w[m<0].sum()),unsupported_off_td=int(game.unsupported_off_td),unsupported_fumbles=int(game.unsupported_fumbles),
            joint_paths_retained_in_research_artifact=True)

def build(slate,score,points,dist,qb,audit,rd,idict,root,generated,evidence_at):
    p=index(points);x=index(dist);q=index(qb)
    if set(p.index)!=set(x.index) or set(q.index)!=set(p.loc[p.prior_pos.eq("QB")].index):raise ValueError("Forecast coverage mismatch")
    scores={g["game_id"]:g for g in score["games"]}
    a=slate.merge(audit,on="game_id",validate="one_to_one")
    if len(a)!=len(slate) or len(a)!=len(audit) or set(scores)!=set(a.game_id):raise ValueError("Slate coverage")
    if a.td_geometry_mismatch.sum()!=0:raise ValueError("Unsupported geometry")
    results=[];counts={"players":0,"roster_matched":0,"names_matched":0,"injury_report_matched":0,"adverse_reported":0,"other_team_evidence":0}
    for g in a.itertuples(index=False):
        if pd.Timestamp(g.kickoff)<=pd.Timestamp(generated):raise ValueError("Cannot generate pregame output after kickoff")
        rows=dist.loc[dist.game_id.eq(g.game_id)]
        summaries,sim=path_summary(root/(g.game_id+".npz"),g,rows)
        players=[]
        for r in rows.itertuples(index=False):
            k=(g.game_id,r.team,r.player_id);v=p.loc[k]
            if r.position!=v.prior_pos or not np.isclose(r.point_ppr,v.component):raise ValueError("Point mismatch")
            if r.position=="QB":
                b=q.loc[k];selected=intervals(b["mean"],b.p10,b.p50,b.p90,b.prob10,b.prob20,"blend75_empirical_local","full_game")
            else:selected=intervals(r.distribution_mean,r.p10,r.p50,r.p90,r.prob10,r.prob20,"phase36_integrated","regulation_only")
            ev=evidence((r.team,r.player_id),rd,idict)
            counts["players"]+=1;counts["roster_matched"]+=int("CURRENT_WEEK_ROSTER_NOT_MATCHED" not in ev["flags"])
            counts["names_matched"]+=int(ev["name"] is not None);counts["injury_report_matched"]+=int(bool(ev["injury_report_status"]))
            counts["adverse_reported"]+=int("ADVERSE_GAME_STATUS_REPORTED" in ev["flags"]);counts["other_team_evidence"]+=int(bool(ev["other_roster_teams"]))
            players.append(dict(player_id=r.player_id,team=r.team,position=r.position,name=ev["name"],prior_active=bool(v.last6>=5),
                point_ppr=scalar(v.component),point_model="component",point_scope="full_game",distribution=selected,
                regulation_scenario=intervals(r.distribution_mean,r.p10,r.p50,r.p90,r.prob10,r.prob20,"phase36_integrated","regulation_only"),
                regulation_stat_summary=summaries[(r.team,r.player_id)],availability_evidence=ev))
        sc=scores[g.game_id]
        if sc["home_team"]!=g.home_team or sc["away_team"]!=g.away_team:raise ValueError("Score team mismatch")
        if not np.isclose(sum(probability(sc[k]) for k in ("home_win","away_win","tie")),1):raise ValueError("Score probability mass")
        results.append(dict(schema=SCHEMA,mode="prospective_shadow",publication_allowed=False,game_id=g.game_id,
            season=int(g.season),week=int(g.week),kickoff=str(g.kickoff),home_team=g.home_team,away_team=g.away_team,
            generated_at=generated,availability_snapshot_retrieved_at=evidence_at,score=sc,
            fantasy=sorted(players,key=lambda v:(v["team"],v["position"],-v["point_ppr"])),simulation=sim,warnings=WARNINGS))
    return results,counts

class Tests(unittest.TestCase):
    def test_missing(self):
        e=evidence(("A","P"),{},{});self.assertFalse(e["active_confirmed"]);self.assertIn("NO_GAME_STATUS_REPORT",e["flags"])
    def test_adverse(self):
        e=evidence(("A","P"),{}, {("A","P"):pd.DataFrame({"report_status":["Out","Questionable"]})})
        self.assertIn("ADVERSE_GAME_STATUS_REPORTED",e["flags"]);self.assertIn("CONFLICTING_SOURCE_VALUES",e["flags"])
    def test_stats(self):
        self.assertAlmostEqual(weighted_summary([1,3],np.array([.5,.5]))["mean"],2.)

def main():
    root=Path("reports");out=root/"prime_live_payload";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness";ex=root/"live_player_exact";sim=root/"live_integrated_shadow"
    paths=[ready/"report.json",ready/"upcoming_games.csv",root/"live_score_shadow/report.json",ex/"report.json",ex/"ppr_points.parquet",
      ex/"qb_distribution.parquet",sim/"report.json",sim/"player_distributions.parquet",sim/"path_audit.csv",
      ready/"retrieved_weekly_rosters.parquet"]
    rd=readjson(paths[0]);score=readjson(paths[2]);exact=readjson(paths[3]);sr=readjson(paths[6])
    yr,wk=rd["season"],rd["week"]
    if any((r["season"],r["week"])!=(yr,wk) for r in (score,exact,sr)):raise ValueError("Mixed forecast vintages")
    injpath=ready/f"injuries_{yr}.parquet";paths.append(injpath)
    slate=pd.read_csv(paths[1]);points,qb,dist=[pd.read_parquet(f) for f in (paths[4],paths[5],paths[7])]
    audit=pd.read_csv(paths[8]);roster,inj=[pd.read_parquet(f) for f in paths[9:11]]
    r,i=lookup_evidence(roster,inj,yr,wk)
    generated=pd.Timestamp.now(tz="UTC").isoformat()
    games,counts=build(slate,score,points,dist,qb,audit,r,i,sim,generated,rd["retrieved_at_utc"])
    if counts["players"]!=exact["players"] or len(games)!=sr["games"]:raise ValueError("Final coverage")
    for g in games:
        (out/(g["game_id"]+".json")).write_text(json.dumps(g,allow_nan=False,separators=(",",":"))+"\n")
    manifest=dict(schema=SCHEMA,mode="prospective_shadow",publication_allowed=False,season=yr,week=wk,generated_at=generated,
        games=len(games),**counts,attempts=sr["attempted"],valid_paths=sr["valid"],
        source_runs={"readiness":50114177151,"scores":50114848872,"players":50117929007,"paths":50119175195},
        sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        matchups=[dict(game_id=g["game_id"],home_team=g["home_team"],away_team=g["away_team"],kickoff=g["kickoff"],file=g["game_id"]+".json") for g in games],
        blockers=["No verified active lineup/injury timestamps; forecasts unadjusted","No prospective accuracy results","Website integration and production approval pending"],warnings=WARNINGS)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print("PRIME_LIVE_PAYLOAD",json.dumps({k:v for k,v in manifest.items() if k not in ("sha256","matchups","warnings")}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
