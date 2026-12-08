import sys, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
F=['bmi','female','age','srh_poor','urban']
rng=np.random.default_rng(42)
def inter(d):
    X=d[F].astype(float); Z=(X-X.mean())/X.std(); Z['bmi_x_male']=Z.bmi*(1-d.female)
    return LogisticRegression(C=1e6,max_iter=3000).fit(Z,d.crp_high).coef_[0][-1]
out={}
for nm,f,hh in [('2014',sys.argv[1],'hhid14'),('2007',sys.argv[2],'hhid07')]:
    d=pd.read_csv(f,dtype={hh:str}); est=inter(d)
    g=d[hh].values; u=np.unique(g); ix=pd.Series(np.arange(len(d))).groupby(g).apply(list)
    bs=[]
    for _ in range(300):
        s=np.concatenate([ix[h] for h in rng.choice(u,len(u))]); bs.append(inter(d.iloc[s]))
    bs=np.array(bs); print(nm,'BMIxmale',round(est,3),'95%CI',np.percentile(bs,[2.5,97.5]).round(3),'p',2*min((bs>=0).mean(),(bs<=0).mean()))
