import os, sys, numpy as np, pandas as pd
src=open('src/audit_two_waves.py').read(); cut=src.index('res = {w: run')
exec(src[:cut].replace('F14, F07, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)','OUT="/tmp/x"'))
R={}
for w,f,hh in [('14',sys.argv[1],'hhid14'),('07',sys.argv[2],'hhid07')]:
    df=run(f,hh,w)[6]; R[w]=(df,hh)
rng=np.random.default_rng(1)
def gaps(df,ix):
    p=df.p_oof.values[ix]; y=df.crp_high.values[ix]; 
    def f(m): return ((p[m]<0.155)&(y[m]==1)).sum()/max(y[m].sum(),1)*100
    fe=df.female.values[ix]; ur=df.urban.values[ix]; q=pd.qcut(df.lnpce.rank(method='first'),5,labels=False).values[ix]
    return np.array([f(fe==0)-f(fe==1), f(ur==0)-f(ur==1), f(q<=1)-f(q>=3)])
B={}
for w,(df,hh) in R.items():
    g=df[hh].values; u=np.unique(g); idx=pd.Series(np.arange(len(df))).groupby(g).apply(np.array)
    est=gaps(df,np.arange(len(df)))
    bs=np.array([gaps(df,np.concatenate([idx[h] for h in rng.choice(u,len(u))])) for _ in range(500)])
    B[w]=(est,bs)
d=B['14'][0]-B['07'][0]; bd=B['14'][1]-B['07'][1]
for k,nm in enumerate(['sex','rural','poor']):
    print(nm,'2014-2007 diff',round(d[k],1),'95%CI',np.percentile(bd[:,k],[2.5,97.5]).round(1),'p',2*min((bd[:,k]<=0).mean(),(bd[:,k]>=0).mean()))
