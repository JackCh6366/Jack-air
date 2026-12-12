# 重建版 prep2.py：與原 P版程式/prep2.py 內容相同，只把兩個資料檔路徑改為 數據資料/ 的實際檔名（2026-12-10 重建）
import os
DATA=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),'數據資料')

import pandas as pd,numpy as np,glob,warnings,os
warnings.filterwarnings('ignore')
P=pd.Period
x_=pd.ExcelFile(os.path.join(DATA,'11地假期辦公日曆與選舉日_2011-2026.xlsx'));h=x_.parse('假期總表');e=x_.parse('選舉日')
h['日期']=pd.to_datetime(h['日期']);e['日期']=pd.to_datetime(e['日期'])
cities={'香港':'香港','東京成田':'東京成田・大阪關西','大阪關西':'東京成田・大阪關西','首爾仁川':'首爾仁川','曼谷':'曼谷蘇凡納布','新加坡':'新加坡','上海浦東':'上海浦東','胡志明市':'胡志明市','馬尼拉':'馬尼拉','吉隆坡':'吉隆坡'}
days=pd.date_range('2010-11-01','2027-02-28');OFF=['放假','補假','調整放假','放假（選舉）']
mser=pd.Series(days.to_period('M'),index=days)
def daily(loc):
    s=h[h['地點']==loc];wkend=pd.Series(days.dayofweek>=5,index=days)
    hs=pd.Series(days.isin(set(s[s['類型'].isin(OFF)]['日期'])),index=days);ms=pd.Series(days.isin(set(s[s['類型']=='補班']['日期'])),index=days)
    return (wkend|hs)&~ms,hs&~wkend,ms
def monthfeat(loc,pre):
    isoff,wk,ms=daily(loc);v=isoff.values;n=len(v);runs=[];i=0
    while i<n:
        if v[i]:
            j=i
            while j+1<n and v[j+1]:j+=1
            runs.append((i,j));i=j+1
        else:i+=1
    idx=pd.period_range('2011-01','2026-12',freq='M')
    F=pd.DataFrame(0,index=idx,columns=[f'{pre}_休假天數(含週末)',f'{pre}_平日假日天數',f'{pre}_補班天數',f'{pre}_連假次數(≥3天含平日假)',f'{pre}_最長連假天數'])
    F.iloc[:,0]=isoff.groupby(mser).sum().reindex(idx).values;F.iloc[:,1]=wk.groupby(mser).sum().reindex(idx).values;F.iloc[:,2]=ms.groupby(mser).sum().reindex(idx).values
    for a,b in runs:
        L_=b-a+1
        if L_>=3 and wk.iloc[a:b+1].any():
            m=days[a].to_period('M')
            if m in F.index:F.loc[m,f'{pre}_連假次數(≥3天含平日假)']+=1;F.loc[m,f'{pre}_最長連假天數']=max(F.loc[m,f'{pre}_最長連假天數'],L_)
    return F
tw=monthfeat('台灣','TW');tw['TW_春節月']=0
for t_ in h[(h['地點']=='台灣')&h['假期名稱（中文）'].str.contains('除夕')]['日期']:tw.loc[t_.to_period('M'),'TW_春節月']=1
tw['TW_選舉月']=0
for t_ in e[e['地點']=='台灣']['日期']:tw.loc[t_.to_period('M'),'TW_選舉月']=1
tw['週末天數']=(pd.Series(days.dayofweek>=5,index=days).groupby(mser).sum().reindex(tw.index)).values
dest={c:monthfeat(l,'目的地') for c,l in cities.items()}
dd=pd.read_excel(os.path.join(DATA,'11511監督式學習專案資料處理調整內容1204_已補齊.xlsx')).rename(columns={'曼谷蘇凡納布':'曼谷'})
dd['date']=[P(year=a+1911,month=b,freq='M') for a,b in zip(dd['年度'],dd['月份'])]
cols=list(cities);wide=dd.sort_values('date').set_index('date')[cols].astype(float)
wide_full=wide.reindex(pd.period_range('2011-01','2026-11',freq='M'))
long=wide_full.stack(future_stack=True).reset_index();long.columns=['date','城市','旅客量'];long=long.sort_values(['城市','date']).reset_index(drop=True)
def lab(v):return np.nan if pd.isna(v) else 'A' if v>=200000 else 'B' if v>=100000 else 'C' if v>=50000 else 'D'
long['等級']=long['旅客量'].map(lab)
g=long.groupby('城市')['旅客量']
for k in [1,2,3,12]:long[f'lag{k}']=g.shift(k)
long['滾動均3']=g.transform(lambda s:s.shift(1).rolling(3).mean());long['滾動均12']=g.transform(lambda s:s.shift(1).rolling(12).mean())
long['去年同月比']=g.shift(1)/g.shift(13);long['lag1等級']=long['lag1'].map(lab);long['lag12等級']=long['lag12'].map(lab)
w=np.log1p(wide_full);ratio={c:(wide_full.drop(columns=c)/wide_full.drop(columns=c).shift(1)).replace([np.inf],np.nan).median(axis=1) for c in cols}
pm={c:w.drop(columns=c).mean(axis=1) for c in cols}
long['同月其他機場log均值']=[pm[r.城市][r.date] for r in long.itertuples()];long['同月其他機場月增率中位數']=[ratio[r.城市][r.date] for r in long.itertuples()]
long['西元年']=long.date.dt.year;long['月']=long.date.dt.month
long['疫情期']=((long.date>=P('2020-02'))&(long.date<=P('2023-02'))).astype(int)
long=long.join(tw,on='date')
dm=pd.concat([dest[c].assign(城市=c) for c in cols]).rename_axis('date').reset_index();long=long.merge(dm,on=['date','城市'],how='left')
ty=[('2012-08-02','全'),('2013-07-12','半'),('2013-07-13','全'),('2013-08-21','半'),('2014-07-23','全'),('2015-08-07','半'),('2015-08-08','全'),('2015-09-28','全'),('2015-09-29','全'),('2016-09-27','全'),('2016-09-28','全'),('2017-07-29','半'),('2017-07-30','全'),('2019-09-30','全'),('2019-10-01','區'),('2024-07-24','全'),('2024-07-25','全'),('2024-10-02','全'),('2024-10-03','全'),('2024-10-31','全'),('2025-07-07','區'),('2025-11-11','全'),('2026-07-10','全'),('2026-07-11','全'),('2026-07-12','區'),('2026-08-09','區'),('2026-10-22','區'),('2026-10-23','全'),('2026-10-24','全')]
t=pd.DataFrame(ty,columns=['d','k']);t['m']=pd.to_datetime(t['d']).dt.to_period('M')
T=pd.DataFrame(index=pd.period_range('2011-01','2026-12',freq='M'))
T['颱風_全日停班課天數']=t[t.k=='全'].groupby('m').size();T['颱風_半日停班課天數']=t[t.k=='半'].groupby('m').size();T['颱風_分區停班課天數']=t[t.k=='區'].groupby('m').size()
T=T.fillna(0).astype(int);T['颱風_全市停班課天數合計']=T.iloc[:,0]+T.iloc[:,1];T['颱風_停班課月']=(T['颱風_全市停班課天數合計']>0).astype(int)
long=long.join(T,on='date')
L=long.sort_values(['城市','date']).reset_index(drop=True)
for c in ['lag1','lag2','lag3','lag12','滾動均3','滾動均12']:L['ln_'+c]=np.log1p(L[c])
L['ln_yoy']=np.log(L['去年同月比'].replace([np.inf,-np.inf],np.nan).clip(1e-3,1e3));L['ln_y']=np.log1p(L['旅客量'])
L['m_sin']=np.sin(2*np.pi*L['月']/12);L['m_cos']=np.cos(2*np.pi*L['月']/12)
for c in cols:L['c_'+c]=(L['城市']==c).astype(int)
L['trend_m']=L['ln_lag1']-L['ln_lag12']
base=['ln_lag1','ln_lag2','ln_lag3','ln_lag12','ln_滾動均3','ln_滾動均12','ln_yoy','m_sin','m_cos','週末天數']
cal=['TW_春節月','TW_平日假日天數','TW_補班天數','TW_連假次數(≥3天含平日假)','TW_最長連假天數','TW_選舉月','目的地_平日假日天數','目的地_最長連假天數']
tyf=['颱風_全日停班課天數','颱風_半日停班課天數','颱風_分區停班課天數']
cdum=['c_'+c for c in cols]
def split1(m):return 'train' if m<=P('2017-12') else 'test' if m<=P('2020-01') else 'skip' if m<=P('2023-02') else 'valid'
L['s1']=L.date.map(split1)
D=L[L.旅客量.notna()].dropna(subset=['ln_lag12','ln_yoy','ln_lag3']).copy();D['t_mom']=D['ln_y']-D['ln_lag1']
def mape(y,p):y=np.asarray(y,float);p=np.asarray(p,float);return np.mean(np.abs(y-p)/y)*100
