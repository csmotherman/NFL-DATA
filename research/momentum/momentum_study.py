"""NFL drive momentum, temporal holdout study. Input nflverse annual PBP parquet."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.metrics import log_loss,brier_score_loss,roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
import json
from scipy.special import expit

COLS='game_id play_id season season_type location home_team away_team posteam fixed_drive fixed_drive_result play_type epa wp game_seconds_remaining half_seconds_remaining game_half score_differential yardline_100 spread_line total_line down interception fumble_lost yards_gained'.split()
def build(f):
    p=pd.read_parquet(f,columns=COLS)
    p=p[(p.season_type=='REG') & (p.location=='Home') & p.fixed_drive.notna() & p.posteam.notna() & p['game_half'].isin(['Half1','Half2'])].copy()
    # Only real possession downs; exclude kickoff and extra points. Use fixed drive identifier.
    p=p[p.down.notna() & p.play_type.isin(['pass','run','no_play','field_goal','punt','qb_kneel','qb_spike'])]
    p=p.sort_values(['game_id','play_id'])
    p['scrim_epa']=p.epa.where(p.play_type.isin(['pass','run','no_play']),0).fillna(0)
    p['turnover']=(p.interception.eq(1)|p.fumble_lost.eq(1)).astype(int)
    p['explosive']=((p.play_type.eq('pass') & p.yards_gained.ge(20))|(p.play_type.eq('run') & p.yards_gained.ge(10))).astype(int)
    # Only offense with possession on first actual down; normally one team per drive.
    keys=['game_id','fixed_drive']
    start=p.drop_duplicates(keys).copy()
    a=p.groupby(keys,sort=False).agg(drive_epa=('scrim_epa','sum'),turnover=('turnover','max'),explosive=('explosive','max'),teams=('posteam','nunique')).reset_index()
    d=start.drop(columns=['turnover','explosive']).merge(a,on=keys,validate='one_to_one')
    d=d.sort_values(['game_id','play_id']).reset_index(drop=True)
    d['home']=d.posteam.eq(d.home_team).astype(int)
    d['sign']=2*d.home-1
    d['home_epa']=d.drive_epa*d.sign
    d['score']=d.fixed_drive_result.isin(['Touchdown','Field goal']).astype(int)
    d['points']=d.fixed_drive_result.map({'Touchdown':7,'Field goal':3}).fillna(0)
    d['home_score_event']=d.score*d.sign
    d['home_turnover_event']=-d.turnover*d.sign
    d['home_explosive_event']=d.explosive*d.sign
    groups=d.groupby(['game_id','game_half'],sort=False)
    for k in ['home_epa','home_score_event','home_turnover_event','home_explosive_event']:
        d[k+'_lag1']=groups[k].shift(1)*d.sign
        d[k+'_lag2']=groups[k].shift(2)*d.sign
    d['momentum']=(d.home_epa_lag1+d.home_epa_lag2)/2
    d['prior_scoring']=d.home_score_event_lag1+d.home_score_event_lag2
    d['prior_takeaway']=d.home_turnover_event_lag1+d.home_turnover_event_lag2
    d['prior_explosive']=d.home_explosive_event_lag1+d.home_explosive_event_lag2
    # Earlier game performance: exclude the two recent drives. A control for persistent mismatch / game form.
    g=d.groupby('game_id',sort=False)
    d['prior_count']=g.cumcount()
    d['earlier_form']=((g.home_epa.cumsum()-d.home_epa-g.home_epa.shift(1).fillna(0)-g.home_epa.shift(2).fillna(0))*d.sign/(d.prior_count-2).clip(lower=1)).where(d.prior_count>2,0)
    d['fav']=d.spread_line*d.sign
    d['time']=d.game_seconds_remaining/60
    d['halftime']=d.half_seconds_remaining/60
    d['diff']=d.score_differential
    d['field']=d.yardline_100
    d['era']=d.season-2010
    d['close']=d['diff'].abs().le(8)
    # Screen present and preceding drives with corrupted team attribution.
    bad=d.teams.ne(1)
    bad_recent=bad.groupby([d.game_id,d.game_half]).shift(1,fill_value=True)|bad.groupby([d.game_id,d.game_half]).shift(2,fill_value=True)
    eligible=d[~bad & ~bad_recent & d.wp.between(.05,.95) & d.half_seconds_remaining.ge(90) & d.fixed_drive_result.notna() & d.momentum.notna()].dropna(subset=['fav','total_line','field','diff','time','halftime','earlier_form'])
    print(f.stem,'plays',len(p),'drives',len(d),'eligible',len(eligible),'games',eligible.game_id.nunique(),flush=True)
    return eligible

def metrics(y,p):
    return dict(logloss=float(log_loss(y,p)),brier=float(brier_score_loss(y,p)),auc=float(roc_auc_score(y,p)))

def bootstrap_diff(d,p0,p1):
    y=d.score.to_numpy()
    loss=lambda p:-(y*np.log(np.clip(p,1e-9,1-1e-9))+(1-y)*np.log(np.clip(1-p,1e-9,1-1e-9)))
    tmp=pd.DataFrame({'game':d.game_id.to_numpy(),'diff':loss(p0)-loss(p1)}).groupby('game').agg(s=('diff','sum'),n=('diff','size'))
    rng=np.random.default_rng(132)
    i=rng.integers(len(tmp),size=(1000,len(tmp)))
    v=tmp.s.to_numpy()[i].sum(axis=1)/tmp.n.to_numpy()[i].sum(axis=1)
    return [float(x) for x in np.quantile(v,[.025,.975])]

def fit(formula,df):
    return smf.glm(formula,data=df,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':df.game_id})
def effect(m,df,var='mom',amount=1,venue=0):
    a=df[df.home==venue].copy(); b=a.copy()
    a[var]=0; b[var]=amount
    return float((m.predict(b)-m.predict(a)).mean()*100)

def main():
    d=pd.concat([build(f) for f in sorted(Path('data').glob('pbp_*.parquet'))],ignore_index=True)
    tr=d[d.season.le(2019)].copy(); te=d[d.season.ge(2021)].copy(); covid=d[d.season.eq(2020)].copy()
    scale=tr.momentum.std(); mu=tr.momentum.mean()
    for x in [tr,te,covid,d]:
        x['mom']=(x.momentum-mu)/scale
    print('counts',len(d),d.game_id.nunique(),len(tr),len(te),len(covid),'mom scale',scale,mu,flush=True)
    # Fixed smooth polynomial controls for state; clock leverage and score/field interactions.
    base='score ~ home + fav + total_line + era + field + I(field**2) + halftime + I(halftime**2) + time + I(time**2) + diff + I(diff**2) + diff:time + diff:halftime + fav:time + earlier_form + np.log1p(prior_count)'
    forms={'baseline':base,'momentum':base+' + mom + home:mom','events':base+' + mom + home:mom + prior_scoring + prior_takeaway + prior_explosive + home:prior_scoring + home:prior_takeaway + home:prior_explosive','close':base+' + mom + home:mom + mom:close + home:mom:close'}
    out={'counts':{'total':len(d),'games':d.game_id.nunique(),'train':len(tr),'test':len(te),'covid':len(covid),'test_games':te.game_id.nunique(),'home_test':int(te.home.sum()),'away_test':int((1-te.home).sum()),'momentum_sd':scale,'momentum_mean':mu},'models':{}}
    bs=fit(base,tr); pbase=bs.predict(te).to_numpy()
    for name,form in forms.items():
        m=bs if name=='baseline' else fit(form,tr)
        p=m.predict(te).to_numpy()
        rec={'test':metrics(te.score,p),'logloss_improvement_ci':bootstrap_diff(te,pbase,p),'train_coef':{i:{'coef':float(m.params[i]),'p':float(m.pvalues[i]),'ci':m.conf_int().loc[i].tolist()} for i in m.params.index if ('mom' in i or 'prior_' in i or i=='home')},'test_home':metrics(te[te.home==1].score,p[te.home==1]),'test_away':metrics(te[te.home==0].score,p[te.home==0])}
        if name!='baseline':
            rec.update({'train_predicted_away_pp':effect(m,te,venue=0),'train_predicted_home_pp':effect(m,te,venue=1)})
        out['models'][name]=rec
        print(name,rec,flush=True)
    # Independent held-out estimate; not used for forecasting holdout; quantify effect and cluster uncertainty.
    for name,sample in [('holdout',te),('2020',covid),('all_non2020',pd.concat([tr,te]))]:
        m=fit(forms['momentum'].replace(' + era','') if sample.season.nunique()==1 else forms['momentum'],sample)
        c=m.cov_params(); av=float(m.params['mom']); hm=av+float(m.params['home:mom'])
        ase=float(np.sqrt(c.loc['mom','mom'])); hse=float(np.sqrt(c.loc['mom','mom']+c.loc['home:mom','home:mom']+2*c.loc['mom','home:mom']))
        # Average marginal effect at zero and +1 SD; delta-method CIs across coefficient covariance
        # approximate pp CI using range in log odds applied to same baseline probabilities
        rec={'away_logodds':av,'away_ci_logodds':[av-1.96*ase,av+1.96*ase],'home_logodds':hm,'home_ci_logodds':[hm-1.96*hse,hm+1.96*hse],'interaction':float(m.params['home:mom']),'interaction_p':float(m.pvalues['home:mom']),'interaction_ci':m.conf_int().loc['home:mom'].tolist()}
        for h,label,beta,se in [(0,'away',av,ase),(1,'home',hm,hse)]:
            z=sample[sample.home==h].copy();z.mom=0
            p0=m.predict(z).clip(1e-8,1-1e-8)
            l=np.log(p0/(1-p0))
            rec[label+'_pp']=float((expit(l+beta)-p0).mean()*100)
            rec[label+'_pp_ci']=[float((expit(l+b)-p0).mean()*100) for b in [beta-1.96*se,beta+1.96*se]]
        out[name]=rec
        print(name,rec,flush=True)
    # Raw descriptive rates by recent team EPA; these are not adjusted.
    bands=pd.cut(te.mom,[-np.inf,-1,1,np.inf],labels=['negative','neutral','positive'])
    out['raw_bands']=te.groupby(['home',bands],observed=True).score.agg(['size','mean']).reset_index().to_dict('records')
    # Flexible predictive sensitivity. Fixed hyperparameters, no holdout tuning.
    features=['home','fav','total_line','era','field','halftime','time','diff','earlier_form','prior_count']
    for name,extra in [('gb_base',[]),('gb_mom',['mom']),('gb_events',['mom','prior_scoring','prior_takeaway','prior_explosive'])]:
        cols=features+extra
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.05,min_samples_leaf=100,l2_regularization=2,random_state=132)
        model.fit(tr[cols],tr.score); pp=model.predict_proba(te[cols])[:,1]
        if name=='gb_base': gbp=pp
        out['models'][name]={'test':metrics(te.score,pp),'logloss_improvement_ci':bootstrap_diff(te,gbp,pp)}
        print(name,out['models'][name],flush=True)
    with open('momentum_results.json','w') as f:json.dump(out,f,indent=2)
    d.to_parquet('drive_study.parquet',index=False)
if __name__=='__main__':main()
