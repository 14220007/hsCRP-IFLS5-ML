"""Bangun dataset analitik IFLS-4 (2007) dengan definisi yang sama seperti build14.py + pce14.py
+ make_model_dataset.py (IFLS-5 2014), untuk audit pembanding.
Pemakaian: python build07.py <folder_dta_hh07> <crp4_public_use_v2017.dta> <out.csv>
"""
import sys, numpy as np, pandas as pd
D, CRP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
K = ['hhid07', 'pid07']
rd = lambda f, cols=None: pd.read_stata(f"{D}/{f}.dta", columns=cols, convert_categoricals=False)
def miss(s, codes=(8, 9, 98, 99, 998, 999)):
    return s.where(~s.isin(codes))

# ---------------- PCE 2007 (port pce14.py; kode item IFLS-4 identik) ----------------
ht = rd('htrack', ['hhid07', 'commid07', 'sc010707', 'sc020707', 'sc030707'])
ht = ht.dropna(subset=['hhid07']).drop_duplicates('hhid07')
ht['kab'] = ht.sc010707 * 100 + ht.sc020707
ht['kec'] = ht.kab * 1000 + ht.sc030707
geo = ht.set_index('hhid07')[['commid07', 'kec', 'kab']]

def impute(w):
    w = w.join(geo, how='left')
    items = [c for c in w.columns if c not in geo.columns]
    for c in items:
        w[c] = w[c].clip(upper=w[c].quantile(0.999))
        for g in ['commid07', 'kec', 'kab']:
            w[c] = w[c].fillna(w.groupby(g)[c].transform('median'))
        w[c] = w[c].fillna(w[c].median())
    return w[items]

def long_to_wide(f, typ, vals, xcols):
    d = rd(f)
    for v, x in zip(vals, xcols):
        d.loc[d[x] == 3, v] = 0
        d.loc[d[x].isin([5, 6, 7, 8, 9]), v] = np.nan
    w = d.pivot_table(index='hhid07', columns=typ, values=vals, aggfunc='last')
    w.columns = [f"{a}{b}" for a, b in w.columns]
    return w

k1 = impute(long_to_wide('b1_ks1', 'ks1type', ['ks02', 'ks03'], ['ks02x', 'ks03x']))
food_items = ['A','AA','B','BA','C','CA','D','DA','E','EA','F','FA','G','GA','H','HA','I','IA','IB',
              'J','K','L','M','N','OA','OB','P','Q','R','S','T','U','V','W','X','Y','Z']
xfood = sum(k1.get(f'ks02{i}', 0) + k1.get(f'ks03{i}', 0) for i in food_items) * 52 / 12
k2 = long_to_wide('b1_ks2', 'ks2type', ['ks06'], ['ks06x'])
k2 = impute(k2[[c for c in k2.columns if c != 'ks06']])
k2['ks06A'] = k2[['ks06A1', 'ks06A2', 'ks06A3', 'ks06A4']].sum(axis=1)
xnonfood2 = k2[['ks06A', 'ks06B', 'ks06C', 'ks06C1', 'ks06D', 'ks06E', 'ks06F1']].sum(axis=1)
k3 = impute(long_to_wide('b1_ks3', 'ks3type', ['ks08', 'ks09a'], ['ks08x', 'ks09ax']))
xnonfood3 = (k3[[f'ks08{i}' for i in 'ABCDEF']].sum(axis=1)
             + k3[[f'ks09a{i}' for i in 'ABCDF' if f'ks09a{i}' in k3]].sum(axis=1)) / 12
k0 = rd('b1_ks0').drop_duplicates('hhid07').set_index('hhid07')
for v in ['ks07a', 'ks10aa', 'ks11aa', 'ks12aa']:
    k0.loc[k0[v + 'x'] == 3, v] = 0
    k0.loc[k0[v + 'x'].isin([5, 6, 7, 8, 9]), v] = np.nan
k0 = impute(k0[['ks07a', 'ks10aa', 'ks11aa', 'ks12aa']])
inonfood = k0['ks07a']; xeduc = (k0['ks10aa'] + k0['ks11aa'] + k0['ks12aa']) / 12
kr = rd('b2_kr', ['hhid07', 'kr04ax', 'kr05ax', 'kr04a', 'kr05a']).drop_duplicates('hhid07').set_index('hhid07')
for a in ['kr04', 'kr05']:
    v = kr[a + 'a'].where(kr[a + 'a'] < 99999995)
    kr[a] = np.where(kr[a + 'ax'] == 1, v / 12, np.where(kr[a + 'ax'] == 2, v, np.nan))
    kr.loc[kr[a + 'ax'].isna(), a] = np.nan
renter = kr.kr04ax.notna()
kri = impute(kr[['kr04', 'kr05']].assign(kr04=lambda x: x.kr04.where(renter), kr05=lambda x: x.kr05.where(~renter)))
xhouse = pd.Series(np.where(renter, kri.kr04, kri.kr05), index=kri.index)
ex = pd.DataFrame({'xfood': xfood, 'xnonfood2': xnonfood2, 'xnonfood3': xnonfood3,
                   'inonfood': inonfood, 'xeduc': xeduc, 'xhouse': xhouse})
ex['hhexp'] = ex.xfood + ex[['xnonfood2', 'xnonfood3', 'inonfood', 'xeduc', 'xhouse']].sum(axis=1, min_count=1)
pt = rd('ptrack', ['hhid07', 'pid07', 'member07', 'pidlink'])
ex = ex.join(pt[pt.member07 == 1].groupby('hhid07').size().rename('hhsize'), how='left')
ex['pce'] = ex.hhexp / ex.hhsize
ex = ex[ex.pce.notna() & (ex.pce > 0)]
ex['lnpce'] = np.log(ex.pce)
pce = ex[['pce', 'lnpce', 'hhsize']].reset_index()

# ---------------- Individu (port build14.py) ----------------
ar = rd('bk_ar1', K + ['pidlink', 'ar07', 'ar09', 'ar13'])
base = ar.merge(pt[K + ['member07']], on=K, how='left')
base = base[(base.member07 == 1) & (base.ar09.between(15, 120))].copy()
base['female'] = (base.ar07 == 3).astype(float).where(base.ar07.notna())
base['age'] = base.ar09
sc = rd('bk_sc', ['hhid07', 'sc05', 'sc010707']).drop_duplicates('hhid07')
sc['urban'] = (sc.sc05 == 1).astype(float); sc['province'] = sc.sc010707
base = base.merge(sc[['hhid07', 'urban', 'province']], on='hhid07', how='left')
dl = rd('b3a_dl1', K + ['dl04', 'dl06'])
lvl = {2: 1, 72: 1, 11: 1, 3: 2, 4: 2, 73: 2, 12: 2, 5: 3, 6: 3, 74: 3, 15: 3, 14: 2,
       60: 4, 61: 4, 62: 4, 63: 4, 13: 4, 17: 1, 90: 0}
dl['educ'] = np.where(dl.dl04 == 3, 0, dl.dl06.map(lvl))
base = base.merge(dl[K + ['educ']], on=K, how='left')
base = base.merge(pce, on='hhid07', how='left')
km = rd('b3b_km', K + ['km01a', 'km04', 'km08'])
km['smoke_status'] = np.select([km.km01a == 3, (km.km01a == 1) & (km.km04 == 3), (km.km01a == 1) & (km.km04 == 1)],
                               [0, 1, 2], np.nan)
km['cig_day'] = np.where(km.smoke_status == 2, km.km08, 0); km.loc[km.smoke_status.isna(), 'cig_day'] = np.nan
base = base.merge(km[K + ['smoke_status', 'cig_day']], on=K, how='left')
kk2 = rd('b3b_kk2', K + ['kktype', 'kk02m', 'kk02o'])
kk2['days'] = np.where(kk2.kk02m == 3, 0, miss(kk2.kk02o, (8, 9, 98, 99)))
pa = kk2[kk2.kktype.isin(['A', 'B', 'C'])].pivot_table(index=K, columns='kktype', values='days', aggfunc='last')
pa.columns = ['pa_vig_days', 'pa_mod_days', 'pa_walk_days']
base = base.merge(pa.reset_index(), on=K, how='left')
kk1 = rd('b3b_kk1', K + ['kk01'])
kk1['srh_poor'] = kk1.kk01.isin([3, 4]).astype(float).where(kk1.kk01.isin([1, 2, 3, 4]))
base = base.merge(kk1[K + ['srh_poor']], on=K, how='left')
cd = rd('b3b_cd3', K + ['cdtype', 'cd05'])
cd['y'] = (cd.cd05 == 1).astype(float).where(cd.cd05.isin([1, 3]))
cdw = cd.pivot_table(index=K, columns='cdtype', values='y', aggfunc='last')
cdw['n_chronic'] = cdw.sum(axis=1, min_count=8)
base = base.merge(cdw[['n_chronic']].reset_index(), on=K, how='left')
num = lambda d, c: d[c].where((d[c] > 0) & (d[c] < 990))
u1 = rd('bus1_1'); u2 = rd('bus1_2'); u3 = rd('bus2_3')
u = u1[K + ['us06', 'us07a1', 'us07b1']].merge(u2[K + ['us04', 'us07c1', 'us06a']], on=K, how='outer')
u['weight'] = num(u, 'us06'); u['height'] = num(u, 'us04')
u['bmi'] = u.weight / (u.height / 100) ** 2
u.loc[~u.bmi.between(10, 70), 'bmi'] = np.nan
sbp = pd.concat([num(u, c) for c in ['us07b1', 'us07c1']], axis=1).mean(axis=1)
u['sbp'] = sbp.fillna(num(u, 'us07a1'))
u = u.merge(u3[K + ['us215a']], on=K, how='left')
u['pregnant'] = (u.us215a == 1).astype(float)
base = base.merge(u[K + ['bmi', 'sbp', 'pregnant']], on=K, how='left')

# ---------------- CRP 2007 (nilai setara plasma gelombang 5) ----------------
c = pd.read_stata(CRP, convert_categoricals=False)
c = c[['hhid07', 'pid07', 'crp4_plas_equi5', 'pwt07DBSXa']].rename(columns={'crp4_plas_equi5': 'crp_plas_equi'})
c = c.dropna(subset=['crp_plas_equi'])
c['crp_high'] = (c.crp_plas_equi >= 3).astype(int)
c['crp_acute'] = (c.crp_plas_equi > 10).astype(int)
c['in_dbs'] = 1
base = base.merge(c, on=K, how='left'); base['in_dbs'] = base.in_dbs.fillna(0)

# ---------------- Kriteria model (port make_model_dataset.py) ----------------
CORE = ['age', 'female', 'educ', 'pce', 'smoke_status', 'bmi', 'sbp', 'pa_walk_days']  # n_chronic dikecualikan: di IFLS-4 modul CD3 hanya terisi ~47% responden
flow = {'DBS CRP, umur >=15, anggota RT 2007': int((base.in_dbs == 1).sum())}
s = base[base.in_dbs == 1]
flow['kecuali hamil'] = int((s.pregnant == 1).sum()); s = s[s.pregnant != 1]
flow['kecuali CRP >10'] = int((s.crp_acute == 1).sum()); s = s[s.crp_acute == 0]
n0 = len(s); s = s.dropna(subset=CORE + ['srh_poor', 'urban']); flow['kecuali prediktor tidak lengkap'] = n0 - len(s)
flow['akhir'] = len(s)
s.to_csv(OUT, index=False)
print(flow)
print(f"n = {len(s)}, kasus CRP>=3 = {s.crp_high.sum()} ({s.crp_high.mean()*100:.1f}%)")
