"""Humidity sensitivity conditional on wind, temperature and reported precipitation."""
from pathlib import Path
import json
import pandas as pd, numpy as np
import statsmodels.formula.api as smf
from weather_analysis import BASE,WEATHER,contrast,metrics,boot
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
x=pd.read_parquet('weather_game_sample.parquet')
x['humidity']=pd.to_numeric(x.weather.str.extract(r'Humidity\s*:\s*(\d+)',expand=False),errors='coerce')
x=x[x.humidity.between(0,100)].copy();x['humid10']=x.humidity/10;x['hot_humid']=x.heat*x.humid10
x['abs_prior_margin']=x.prior_margin.abs();a=x[x.season!=2020].copy()
out={'covered_games':len(x),'eligible_non2020':len(a),'results':{}}
for y,w in [('reg_total',None),('pass_epa','dropbacks'),('rush_epa','rushes'),('completion_pct','attempts')]:
    m=smf.wls(y+'~'+BASE.replace('abs_spread','abs_prior_margin')+'+'+WEATHER+'+humid10+hot_humid',data=a,weights=a[w] if w else np.ones(len(a))).fit(cov_type='HC3')
    out['results'][y]={'humidity_40_to_80_at_65F':contrast(m,{'humid10':4}),'humidity_40_to_80_at_90F':contrast(m,{'humid10':4,'hot_humid':4})}
    print(y,out['results'][y],flush=True)
train=x[x.season<=2019];test=x[x.season>=2021]
base=['era','prior_total','prior_margin','abs_prior_margin','wind10','wind_hi','cold','heat','rain','snow','unknown'];cat=['stadium_id','home_team','away_team','month']
p=[]
for ext in [[],['humid10','hot_humid']]:
    pre=ColumnTransformer([('n',StandardScaler(),base+ext),('c',OneHotEncoder(handle_unknown='ignore'),cat)])
    m=make_pipeline(pre,Ridge(alpha=15));m.fit(train,train.reg_total);p.append(m.predict(test))
out['forecast']={'n_train':len(train),'n_test':len(test),'base_weather':metrics(test.reg_total,p[0]),'humidity':metrics(test.reg_total,p[1]),'rmse_gain_ci':boot(test.reg_total,p[0],p[1])}
print(out['forecast'],flush=True)
Path('weather_humidity_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
