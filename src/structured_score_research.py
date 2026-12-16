"""Football-specific regulation scoring distributions, matched historical benchmark.

Use reconciled scoring bundles and prior-season paired possession counts.
The possession model is a count-level proxy, not an ordered drive simulator.
No actual test-game possession counts or scoring marks enter forecasts.
"""
from pathlib import Path
import hashlib,json,time,unittest,zlib
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_drive_audit import scoring_ledger
from data_join_audit import play_masks
from data_contract import normalize_teams
from nfl_edge import configure_cache
from long_game_benchmark import KEY,Y,COLS
from advanced_game_tournament import distribution,matched_summary
from final_score_research import compress,extend,ot_kernel,grade_one,aggregate_keys,validate,FINAL,factors,calibrated,margin_bin,total_bin,counts

N=10000
MODELS={"compact_a1000":False,"rich_half3":True}
FIELDS=list(dict.fromkeys(COLS+"".split()+"""fixed_drive play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id complete_pass down field_goal_attempt""".split()))
def reconstruct(raw,d):
    p=normalize_teams(raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(d.game_id)].copy())
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
    p=scoring_ledger(p).sort_values(["game_id","play_id"])
    if (p.unknown_score_flag|p.negative_delta).any():raise ValueError("Bad scoring ledger")
    p=p.loc[p.qtr.between(1,4)].copy()
    events=[];drives=[]
    legal=play_masks(p)["scrimmage"]|p.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])
    for gid,g in p.loc[legal].groupby("game_id"):
        valid=g.loc[g.fixed_drive.notna()&g.posteam.notna()]
        if valid.empty:raise ValueError("No possession IDs")
        # Count distinct (fixed_drive, offense) pairs; ambiguity and missing
        # snaps are measured rather than claiming official drive totals.
        pairs=valid[["fixed_drive","posteam"]].drop_duplicates()
        first=g.iloc[0];mixed=int(pairs.fixed_drive.duplicated().sum())
        drives.append(dict(game_id=gid,home_drives=int(pairs.posteam.eq(first.home_team).sum()),
            away_drives=int(pairs.posteam.eq(first.away_team).sum()),legal_snaps=len(g),
            missing_drive=int((g.fixed_drive.isna()|g.posteam.isna()).sum()),mixed_drive=mixed))
    # Combine a six-point event with its immediately following successful
    # same-side try; failed tries leave a six-point mark. Opponent return
    # points and other events remain separate. Never infer unobserved points.
    for gid,g in p.loc[p.scoring_event].groupby("game_id"):
        bundles=[]
        for r in g.itertuples(index=False):
            for side in ("home","away"):
                val=getattr(r,side+"_delta")
                if pd.isna(val) or val==0:continue
                if val<0 or val!=int(val):raise ValueError("Invalid score increment")
                val=int(val);conversion=(r.two_point_attempt==1 or r.extra_point_attempt==1)
                if conversion and val in (1,2) and bundles and bundles[-1][0]==side and bundles[-1][1]==6:
                    bundles[-1]=(side,6+val)
                else:bundles.append((side,val))
        events.extend(dict(game_id=gid,side=side,points=value) for side,value in bundles)
    e=pd.DataFrame(events,columns=["game_id","side","points"])
    v=pd.DataFrame(drives)
    if set(v.game_id)!=set(d.game_id):raise ValueError("Missing drive game")
    if (v[["home_drives","away_drives"]]<=0).any().any():raise ValueError("Invalid possession counts")
    sums=e.groupby(["game_id","side"]).points.sum().unstack(fill_value=0).reindex(index=d.game_id,columns=["home","away"]).fillna(0)
    np.testing.assert_array_equal(sums.to_numpy(),d[Y].to_numpy())
    return e,v

def mark_model(e,v,d,year):
    games=set(d.loc[d.season.between(year-3,year-1),"game_id"])
    past=e.loc[e.game_id.isin(games)];vol=v.loc[v.game_id.isin(games),["home_drives","away_drives"]].to_numpy(int)
    if len(vol)<250 or past.empty:raise ValueError("Insufficient prior scoring history")
    mark,n=np.unique(past.points.to_numpy(int),return_counts=True);q=n/n.sum()
    return mark,q,vol

def simulate(mu,mark,q,volume,kind,rng,n=N):
    mu=np.maximum(0,np.asarray(mu,float));mean=mark@q
    if mean<=0 or not np.isclose(q.sum(),1):raise ValueError("Bad mark distribution")
    if kind=="poisson":
        lam=mu/mean
        a=rng.poisson(lam[None,:,None]*q[None,None,:],size=(n,2,len(mark)))@mark
    elif kind=="shared_volume":
        # Prior paired drive-count ratios induce empirically observed volume
        # covariance; conditional mark counts remain Poisson.
        vol=volume[rng.integers(len(volume),size=n)]/volume.mean(axis=0)
        a=rng.poisson(vol[:,:,None]*(mu/mean)[None,:,None]*q[None,None,:])@mark
    elif kind=="possession":
        # Paired historical opportunity counts, one categorical scoring bundle
        # per opportunity. Includes defensive/ST marks as a team-level proxy,
        # not a literal assignment to an offensive drive.
        vol=volume[rng.integers(len(volume),size=n)]
        rate=mu/(volume.mean(axis=0)*mean)
        if (rate>1).any():raise ValueError("Scoring anchor exceeds opportunity capacity")
        a=np.zeros((n,2),dtype=int)
        for j in range(2):
            # NumPy binomial accepts vector trial counts. Sequential draws
            # generate exact multinomial marks without padding each drive.
            left=rng.binomial(vol[:,j],rate[j]);mass=1.
            for k,value in enumerate(mark):
                draw=left if k==len(mark)-1 else rng.binomial(left,np.clip(q[k]/mass,0,1))
                a[:,j]+=draw*value;left-=draw;mass-=q[k]
    else:raise ValueError("Unknown simulation type")
    return compress(a,np.full(n,1/n))

def mix(a,w,b,q,frac=.5):
    return compress(np.vstack([a,b]),np.r_[w*(1-frac),q*frac])

def rng_for(gid,name):
    return np.random.default_rng(zlib.crc32((str(gid)+"|"+name).encode()))
def grade(a,w,r,inc,prob,label,reg,final):
    m=np.abs(a[:,0]-a[:,1]);ot=float(w[m==0].sum());actual=int(r.home_points==r.away_points)
    key=dict(game_id=r.game_id,season=int(r.season),week=int(r.week),model=label)
    reg.append(dict(**key,ot_prob=ot,ot_actual=actual,ot_brier=(ot-actual)**2,**grade_one(a,w,r.home_points,r.away_points)))
    b,q=extend(a,w,inc,prob)
    final.append(dict(**key,**grade_one(b,q,r.home_score,r.away_score)))

def evaluate(d,p,e,v):
    reg=[];final=[];runtime=[]
    for model,analog in MODELS.items():
        g=p.loc[p.model.eq(model)].merge(d[["game_id"]+FINAL],on="game_id",validate="one_to_one")
        hist=d[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
        history={}
        for yr,t in g.groupby("season",sort=True):
            h=g.loc[g.season.between(yr-3,yr-1)]
            if len(h)<250:continue
            mark,q,volume=mark_model(e,v,d,yr)
            fac=factors(history,yr)
            stat={"n":len(t),"margin_obs":np.zeros(16),"margin_pred":np.zeros(16),"total_obs":np.zeros(7),"total_pred":np.zeros(7)}
            start=time.perf_counter()
            for r in t.itertuples(index=False):
                a,w=distribution(r,h,analog);a,w=compress(a,w)
                inc,prob=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
                y=np.array([[r.home_points,r.away_points]],int)
                for key,fn,n in (("margin",margin_bin,16),("total",total_bin,7)):
                    stat[key+"_obs"]+=counts(y,np.ones(1),fn,n);stat[key+"_pred"]+=counts(a,w,fn,n)
                grade(a,w,r,inc,prob,model+"_empirical",reg,final)
                grade(a,calibrated(a,w,fac,"margin"),r,inc,prob,model+"_empirical_margin",reg,final)
                # Same distribution sampled at 10k to quantify numerical
                # Monte Carlo error independently of distribution quality.
                rng=rng_for(r.game_id,model+"_empirical")
                draw=rng.choice(len(a),size=N,p=w)
                b,z=compress(a[draw],np.full(N,1/N))
                grade(b,z,r,inc,prob,model+"_empirical_10k",reg,final)
                for kind in ("poisson","shared_volume","possession"):
                    b,z=simulate(np.array([r.ph,r.pa]),mark,q,volume,kind,rng_for(r.game_id,model+"_"+kind))
                    grade(b,z,r,inc,prob,model+"_"+kind,reg,final)
                    c,k=mix(a,w,b,z)
                    grade(c,k,r,inc,prob,model+"_hybrid_"+kind,reg,final)
            history[int(yr)]=stat
            runtime.append(dict(model=model,season=int(yr),games=len(t),seconds=time.perf_counter()-start,
                scoring_marks=mark.tolist(),mark_probs=q.tolist(),avg_possessions=volume.mean(axis=0).tolist(),
                possession_covariance=float(np.cov(volume.T)[0,1])))
    return pd.DataFrame(reg),pd.DataFrame(final),runtime

class Tests(unittest.TestCase):
    def test_scoring_support(self):
        vol=np.array([[10,10],[12,12],[11,11]])
        for kind in ("poisson","shared_volume","possession"):
            a,w=simulate([21,24],np.array([3,7]),np.array([.5,.5]),vol,kind,np.random.default_rng(42),100000)
            self.assertAlmostEqual(w.sum(),1);self.assertTrue((a>=0).all())
            self.assertFalse(np.isin(a,[1,2,4,5,8,11]).any())
            np.testing.assert_allclose(w@a,[21,24],atol=.3)
    def test_mix(self):
        a,w=mix(np.array([[3,7]]),np.ones(1),np.array([[7,3]]),np.ones(1))
        self.assertEqual(len(a),2);np.testing.assert_allclose(w,[.5,.5])
    def test_capacity(self):
        with self.assertRaises(ValueError):simulate([100,10],np.array([3]),np.ones(1),np.array([[10,10]]),"possession",np.random.default_rng(1),100)
    def test_prior_only(self):
        d=pd.DataFrame({"game_id":[str(i) for i in range(300)],"season":[2024]*299+[2025]})
        e=pd.DataFrame({"game_id":d.game_id,"points":[3]*299+[99]})
        v=pd.DataFrame({"game_id":d.game_id,"home_drives":[10]*300,"away_drives":[10]*300})
        m,q,vol=mark_model(e,v,d,2025)
        np.testing.assert_array_equal(m,[3]);self.assertEqual(len(vol),299)

def main():
    root=Path("reports");out=root/"structured_score_research";out.mkdir(parents=True,exist_ok=True)
    panel=root/"long_game_benchmark/panel.parquet";points=root/"recency_research/point_forecasts.parquet"
    d=pd.read_parquet(panel);p=pd.read_parquet(points);validate(d)
    p=p.loc[p.model.isin(MODELS)].copy()
    if set(p.model)!=set(MODELS) or p.duplicated(["game_id","model"]).any():raise ValueError("Bad forecast archive")
    truth=d.set_index("game_id")
    for _,g in p.groupby("model"):
        np.testing.assert_array_equal(g[Y].to_numpy(),truth.loc[g.game_id,Y].to_numpy())
    configure_cache(Path(".nfl_cache"))
    es=[];vs=[];source=[]
    for yr,g in d.groupby("season",sort=True):
        raw=nfl.load_pbp([int(yr)]).select(FIELDS).to_pandas()
        e,v=reconstruct(raw,g);es.append(e);vs.append(v)
        audit=dict(season=int(yr),games=len(g),marks=len(e),points=int(e.points.sum()),
          mark_counts={str(k):int(n) for k,n in e.points.value_counts().items()},
          missing_drive_snaps=int(v.missing_drive.sum()),legal_snaps=int(v.legal_snaps.sum()),mixed_drive=int(v.mixed_drive.sum()),
          mean_home_drives=float(v.home_drives.mean()),mean_away_drives=float(v.away_drives.mean()))
        source.append(audit);print("STRUCTURED_SOURCE",json.dumps(audit),flush=True)
    e=pd.concat(es,ignore_index=True);v=pd.concat(vs,ignore_index=True)
    e.to_parquet(out/"scoring_bundles.parquet",index=False);v.to_parquet(out/"possession_counts.parquet",index=False)
    reg,final,t=evaluate(d,p,e,v)
    for x in (reg,final):
        if x.duplicated(["game_id","model"]).any() or x.groupby(["season","model"]).game_id.size().unstack().nunique(axis=1).gt(1).any():raise ValueError("Unmatched evaluation")
    rr=matched_summary(reg,"rich_half3_empirical");fr=matched_summary(final,"rich_half3_empirical")
    within=[]
    for model in MODELS:
        for stage,x in (("regulation",reg),("final",final)):
            for row in matched_summary(x.loc[x.model.str.startswith(model+"_")],model+"_empirical"):
                row["stage"]=stage;row["reference"]=model+"_empirical";within.append(row)
    rk=aggregate_keys(reg);fk=aggregate_keys(final)
    reg.to_parquet(out/"regulation_scores.parquet",index=False);final.to_parquet(out/"final_scores.parquet",index=False)
    pd.DataFrame(rr).to_csv(out/"regulation_comparisons.csv",index=False);pd.DataFrame(fr).to_csv(out/"final_comparisons.csv",index=False)
    pd.DataFrame(within).to_csv(out/"within_model_comparisons.csv",index=False)
    report=dict(regulation=rr,final=fr,within=within,regulation_keys=rk,final_keys=fk,source=source,runtime=t,
        input_sha256={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in [panel,points,out/"scoring_bundles.parquet",out/"possession_counts.parquet"]},
        limitations=["Structured draws are 10000 per game per candidate; hybrids mix their finite supports with exact empirical residual support. Empirical_10k isolates sampling error. OT uses exact empirical extension, not simulated OT drives.",
        "Score bundles use observed scoring deltas, combining adjacent same-side TD/try scoring events. All regulation points must reconcile. Possession counts are fixed-drive/offense proxies, including kneels; missing and mixed IDs audited. Defensive/special-team marks use team-level opportunity proxy; no ordered possession, clock, quarter, player or legal OT engine.",
        "Three prior seasons of scoring marks and paired opportunity counts; no actual test-game volume. Expected scoring means anchored to prior point models, not empirically fitted count dispersions. Fixed 50/50 hybrids; current corrected PBP not archived vintages. Historical periods already examined; no production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("STRUCTURED_REGULATION",json.dumps(rr),flush=True);print("STRUCTURED_FINAL",json.dumps(fr),flush=True)
    print("STRUCTURED_WITHIN",json.dumps(within),flush=True);print("STRUCTURED_KEYS",json.dumps(rk),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
