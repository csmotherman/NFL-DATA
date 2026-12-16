"""Advanced forecasting tournament, using the audited 2010–26 panel.
Fixed candidates inspired by state-space, regularization, nonlinear learning,
analog forecasting and CRPS stacking. No random CV or current-year tuning.
Regulation target; final-game and closing-market diagnostics are separate.
Research only.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from long_game_benchmark import KEY,Y,scores,report

def kalman_features(d,q=.30,retain=.67):
    """Gaussian dynamic offense/defense strengths, weekly batch updates.
    State = league points/team, home advantage, team offensive and defensive
    (allowed) deviations. Fixed hyperparameters, not estimated on test outcomes.
    """
    teams=sorted(set(d.home_team)|set(d.away_team));idx={v:i for i,v in enumerate(teams)}
    n=len(teams);dim=2+2*n
    mu=np.r_[22.,2.,np.zeros(2*n)]
    P=np.diag(np.r_[9.,4.,np.full(2*n,16.)]);rows=[];prev=None
    for (year,week),g in d.sort_values(["season","week","gameday","game_id"]).groupby(["season","week"]):
        if prev is not None and prev!=year:
            f=np.r_[1.,1.,np.full(2*n,retain)]
            mu*=f;P=P*f[:,None]*f[None,:]+np.diag(np.r_[2.,1.,np.full(2*n,9.)])
        P+=np.diag(np.r_[.04,.02,np.full(2*n,q)])
        prev=year
        H=np.zeros((2*len(g),dim))
        for i,r in enumerate(g.itertuples(index=False)):
            h,a=idx[r.home_team],idx[r.away_team]
            H[2*i,[0,2+h,2+n+a]]=1
            H[2*i+1,[0,2+a,2+n+h]]=1
            H[2*i,1]=.5*(1-r.neutral);H[2*i+1,1]=-.5*(1-r.neutral)
            pair=H[2*i:2*i+2];p=pair@mu;C=pair@P@pair.T
            rows.append(dict(game_id=r.game_id,kal_home=p[0],kal_away=p[1],kal_margin=p[0]-p[1],kal_total=p.sum(),
                             kal_margin_var=float(np.array([1,-1])@C@np.array([1,-1])),kal_total_var=float(C.sum())))
        z=g[Y].to_numpy(float).ravel();R=np.kron(np.eye(len(g)),np.array([[100.,-5.],[-5.,100.]]))
        # Joint weekly update; same-week results cannot inform another forecast.
        S=H@P@H.T+R;K=np.linalg.solve(S,H@P).T
        mu+=K@(z-H@mu)
        A=np.eye(dim)-K@H
        P=A@P@A.T+K@R@K.T;P=(P+P.T)/2
    return pd.DataFrame(rows)

def point_candidates(d,base):
    core=[c for c in d if c.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]+["neutral","rest_diff","elo_diff"]
    eff=[c for c in d if c.startswith(("home_pre_","away_pre_")) and c not in ("home_pre_games","away_pre_games")]
    dynamic=[c for c in d if c.startswith("kal_")]
    rich=core+eff+dynamic+["week"]
    def fit(tr,te,cols,factory):
        cols=list(dict.fromkeys(c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1))
        if not cols:raise ValueError("Empty features")
        a=[]
        for target in Y:
            m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),factory())
            m.fit(tr[cols],tr[target]);a.append(m.predict(te[cols]))
        return np.maximum(0,np.column_stack(a))
    factories={
        "dynamic_ridge":(core+dynamic,lambda:Ridge(alpha=100.)),
        "rich_ridge":(rich,lambda:Ridge(alpha=200.)),
        "elastic_net":(rich,lambda:ElasticNet(alpha=.10,l1_ratio=.25,max_iter=5000)),
        "small_boost":(rich,lambda:HistGradientBoostingRegressor(max_iter=140,learning_rate=.04,max_leaf_nodes=7,min_samples_leaf=60,l2_regularization=12.,early_stopping=False,random_state=42)),
        "extra_trees":(rich,lambda:ExtraTreesRegressor(n_estimators=120,max_depth=6,min_samples_leaf=40,max_features=.65,n_jobs=1,random_state=42)),
        "analog_knn":(core+["kal_home","kal_away"],lambda:KNeighborsRegressor(n_neighbors=100,weights="distance",p=2)),
        "small_mlp":(core+dynamic+eff,lambda:MLPRegressor(hidden_layer_sizes=(16,),alpha=10.,max_iter=200,solver="lbfgs",random_state=42))
    }
    rows=[];timings=[]
    for year in range(2013,2027):
        tr=d.loc[d.season.lt(year)];te=d.loc[d.season.eq(year)]
        if len(tr)<500 or te.empty:continue
        models={"kalman":np.maximum(0,te[["kal_home","kal_away"]].to_numpy(float)),
                "kalman_slow":np.maximum(0,te[["kal_home_slow","kal_away_slow"]].to_numpy(float)),
                "kalman_fast":np.maximum(0,te[["kal_home_fast","kal_away_fast"]].to_numpy(float))}
        for name,(cols,fac) in factories.items():
            t=time.perf_counter();models[name]=fit(tr,te,cols,fac)
            timings.append(dict(year=year,model=name,seconds=time.perf_counter()-t,train=len(tr)))
        for name,p in models.items():
            z=te[KEY+Y].copy();z["model"]=name;z["ph"]=p[:,0];z["pa"]=p[:,1];rows.append(z)
        print("ADVANCED_YEAR",year,len(te),flush=True)
    x=pd.concat(rows,ignore_index=True)
    if base is not None:
        names=["elo_all","full_all","production_blend","score_all"]
        x=pd.concat([x,base.loc[base.model.isin(names),x.columns]],ignore_index=True)
    if x.duplicated(["game_id","model"]).any():raise ValueError("Duplicate OOS point forecasts")
    return x,pd.DataFrame(timings)

GRID_M=np.arange(-150,151)
GRID_T=np.arange(0,301)
def cdf(x,w,grid):
    order=np.argsort(x,kind="stable");v=x[order];p=np.r_[0,np.cumsum(w[order])]
    return p[np.searchsorted(v,grid,side="right")]
def distribution(row,h,analog=False):
    # Conditional empirical errors: local in pregame score/margin space,
    # with shrinkage to unconditional historical errors. No target actuals.
    a=h[["ph","pa"]].to_numpy(float)
    resid=h[Y].to_numpy(float)-a
    pred=np.array([row.ph,row.pa])
    v=np.maximum(0,np.rint(pred+resid))
    w=np.full(len(h),1/len(h))
    if analog:
        dist=((a[:,0]-a[:,1]-(pred[0]-pred[1]))/6.)**2+((a.sum(axis=1)-pred.sum())/6.)**2
        q=np.exp(-.5*np.minimum(dist,100.));q/=q.sum()
        # fixed 50% broad fallback prevents overconfident small local pools
        w=.5*w+.5*q
    return v,w

def cdf_pair(a,w):
    m=a[:,0]-a[:,1];t=a.sum(axis=1)
    if m.min()<GRID_M[0] or m.max()>GRID_M[-1] or t.max()>GRID_T[-1]:raise ValueError("CDF grid does not cover support")
    return np.r_[cdf(m,w,GRID_M),cdf(t,w,GRID_T)]
def observation_cdf(h,a):
    if abs(h-a)>150 or h+a>300:raise ValueError("Outcome outside grid")
    return np.r_[GRID_M>=h-a,GRID_T>=h+a].astype(float)

def predictive_distributions(points):
    data={};rows=[]
    for name,g in points.groupby("model"):
        for year,t in g.groupby("season"):
            if year<2015:continue
            h=g.loc[g.season.between(year-3,year-1)]
            if len(h)<250:continue
            for r in t.itertuples(index=False):
                for analog in (False,True) if name in ("dynamic_ridge","elo_all","rich_ridge") else (False,):
                    label=name+("_local" if analog else "")
                    a,w=distribution(r,h,analog)
                    data[(int(year),r.game_id,label)]=(a,w,cdf_pair(a,w))
                    rows.append(dict(game_id=r.game_id,season=int(year),week=int(r.week),model=label,**scores(a,w,r.home_points,r.away_points)))
    return pd.DataFrame(rows),data

def learn_weights(G,b,penalty=1.):
    n=len(b);uniform=np.full(n,1/n)
    def loss(w):
        return float(w@G@w-2*b@w+penalty*np.square(w-uniform).sum()),2*(G@w-b+penalty*(w-uniform))
    q=minimize(loss,uniform,jac=True,method="SLSQP",bounds=[(0.,1.)]*n,constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(n)}],options={"ftol":1e-10,"maxiter":150})
    if not q.success:raise ValueError("Stacking fit failed: "+q.message)
    w=np.maximum(q.x,0);return w/w.sum()
def stack(d,distributions,score_rows):
    rows=[];weights=[]
    # Candidate list fixed ex ante, all models on identical support.
    names=["elo_all","full_all","dynamic_ridge","rich_ridge","elastic_net","small_boost","extra_trees","analog_knn","small_mlp","kalman","elo_all_local","dynamic_ridge_local"]
    by_year={};truth=d.set_index("game_id")
    for year,g in d.loc[d.season.ge(2015)].groupby("season"):
        G=np.zeros((len(names),len(names)));b=np.zeros(len(names));count=0
        for r in g.itertuples(index=False):
            keys=[(int(year),r.game_id,k) for k in names]
            if not all(k in distributions for k in keys):continue
            f=np.stack([distributions[k][2] for k in keys])
            y=observation_cdf(r.home_points,r.away_points)
            G+=f@f.T;b+=f@y;count+=1
        by_year[year]=(G,b,count)
    for year in sorted(by_year):
        hist=[v for y,v in by_year.items() if year-3<=y<year]
        n=sum(v[2] for v in hist)
        if n<250:continue
        G=sum(v[0] for v in hist)/n;b=sum(v[1] for v in hist)/n
        w=learn_weights(G,b,.10)
        for k,q in zip(names,w):weights.append(dict(season=int(year),model=k,weight=float(q),train_games=n))
        for r in d.loc[d.season.eq(year)].itertuples(index=False):
            keys=[(int(year),r.game_id,k) for k in names]
            if not all(k in distributions for k in keys):continue
            for label,q in (("crps_stack",w),("equal_stack",np.full(len(w),1/len(w)))):
                support=[];prob=[]
                for key,p in zip(keys,q):
                    if p<1e-12:continue
                    a,v,_=distributions[key];support.append(a);prob.append(p*v)
                a=np.vstack(support);v=np.concatenate(prob);v/=v.sum()
                rows.append(dict(game_id=r.game_id,season=int(year),week=int(r.week),model=label,**scores(a,v,r.home_points,r.away_points)))
    return pd.DataFrame(rows),pd.DataFrame(weights)

def matched_summary(x,baseline="elo_all"):
    rng=np.random.default_rng(42);rows=[]
    for window,z in (("2017_24",x.loc[x.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        base=z.loc[z.model.eq(baseline)].set_index("game_id")
        for name,g in z.groupby("model"):
            g=g.set_index("game_id");idx=g.index.intersection(base.index);g=g.loc[idx];b=base.loc[idx]
            if len(g)<50:continue
            delta=g.margin_crps+g.total_crps-b.margin_crps-b.total_crps
            c=pd.DataFrame({"delta":delta,"season":g.season,"week":g.week}).groupby(["season","week"]).delta.agg(["sum","count"])
            ix=rng.integers(len(c),size=(1000,len(c)))
            boot=c["sum"].to_numpy()[ix].sum(axis=1)/c["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(window=window,model=name,n=len(g),margin_mae=float(g.margin_mae.mean()),total_mae=float(g.total_mae.mean()),margin_crps=float(g.margin_crps.mean()),total_crps=float(g.total_crps.mean()),brier=float(g.brier.mean()),logloss=float(g.logloss.mean()),winner_correct=float(g.winner_correct.mean()),margin80=float(g.margin80.mean()),total80=float(g.total80.mean()),delta95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    out=Path("reports/advanced_game_tournament");out.mkdir(parents=True,exist_ok=True)
    source=Path("reports/long_game_benchmark")
    d=pd.read_parquet(source/"panel.parquet");base=pd.read_parquet(source/"point_forecasts.parquet")
    if d.game_id.duplicated().any():raise ValueError("Duplicate games")
    for q,tag in ((.15,"slow"),(.65,"fast")):
        f=kalman_features(d,q=q).rename(columns={c:c+"_"+tag for c in ("kal_home","kal_away","kal_margin","kal_total","kal_margin_var","kal_total_var")})
        d=d.merge(f,on="game_id",validate="one_to_one")
    d=d.merge(kalman_features(d),on="game_id",validate="one_to_one")
    # No future actuals or market odds in candidate features.
    p,timing=point_candidates(d,base)
    x,support=predictive_distributions(p);s,w=stack(d,support,x)
    x=pd.concat([x,s],ignore_index=True);r=matched_summary(x)
    p.to_parquet(out/"point_forecasts.parquet",index=False);x.to_parquet(out/"distribution_scores.parquet",index=False);w.to_csv(out/"stack_weights.csv",index=False);timing.to_csv(out/"runtime.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"weights":w.to_dict("records"),"limitations":["Regulation targets only in this implementation. Panel excludes early 2010 games without prior team stats. State-space ratings update only after each week; fixed evolution and observation noise, not a fitted Bayesian posterior. Prior three years of annual OOS residuals form joint distributions; local residual weights use forecasts, not realized outcomes. Rounding empirical residuals can distort NFL key scores.","No direct QB, injury, weather, market inputs. MLP, boosting, trees, KNN and regularized models fixed settings; no random cross-validation. Earlier held-out years train convex CRPS ensemble, 2026 repeatedly examined. Week bootstrap does not fully account for temporal/team dependence. All training features explicit; no production changes."]},indent=2,allow_nan=False)+"\n")
    print("ADVANCED_RESULTS",json.dumps(r),flush=True)
    print("ADVANCED_WEIGHTS",w.loc[w.season.ge(2025)].to_json(orient="records"),flush=True)
    print("ADVANCED_RUNTIME",timing.groupby("model").seconds.mean().to_json(),flush=True)
if __name__=="__main__":main()
