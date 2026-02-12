import pandas as pd
import numpy as np
import os
from _01_famous_event_time_series import load_feature_specs
from _02_sign_agreement import load_feature_specs, load_sharpe_with_various_lags
from matplotlib import pyplot as plt

from _02_sign_agreement import plot_stacked_bars
def load_top_k_set(K = 20):
    df = pd.read_csv('data/EtU_1.csv').set_index('month')

    t_start = 36
    list_to_keep = []
    while t_start+1 <= df.shape[0]:
        temp = df.iloc[0:t_start]
        sh = np.sqrt(12) * temp.mean()/temp.std()
        sh = sh.abs().sort_values(ascending=False).head(K)
        list_to_keep = list_to_keep+list(sh.index)
        print('Total', len(list_to_keep), 'Set len', len(set(list_to_keep)))
        t_start = t_start+1
    list_to_keep = list(set(list_to_keep))
    return list(set(list_to_keep))





if __name__ == '__main__':
    # select the top K++
    etu_weights = pd.read_csv('data/EtU_weight.csv').set_index('month')
    r2 = pd.read_csv('data/embed_r2.csv',index_col=0).T


    crsp = pd.read_csv('data/crsp.csv')
    crsp['date'] = pd.to_datetime(crsp['date'])
    crsp.columns = [x.lower() for x in crsp.columns]
    crsp['prc'] = pd.to_numeric(crsp['prc'],errors='coerce')
    crsp['ret'] = pd.to_numeric(crsp['ret'],errors='coerce')
    crsp = crsp.sort_values(['permno','date']).reset_index(drop=True)
    crsp['ret_f'] = crsp.groupby('permno')['ret'].transform('shift',-1)
    crsp['ret_l'] = crsp.groupby('permno')['ret'].transform('shift',1)
    crsp['month'] = crsp['date']+ pd.offsets.MonthEnd(0)

    tot = pd.read_csv('data/topN_permnos_by_month_zero_features.csv').set_index('month')

    tot = tot.reset_index()
    tot['month'] = pd.to_datetime(tot['month'])
    tot.groupby('month')['value'].sum().mean()

    temp = tot.merge(crsp,how='left',on=['month','permno'])
    temp = temp.dropna().copy()
    temp.groupby('month').count()
    tot.groupby('month').count()

    r = temp.groupby('month')[['ret_f','ret']].mean()
    np.sqrt(12) * r.mean()/r.std()

    # v = temp['value'].values
    # np.random.shuffle(v)
    # temp['rnd_v'] = v
    temp['v_abs'] = temp['value'].abs()
    temp['value_abs'] = temp['value']/ temp.groupby('month')['v_abs'].transform('sum')
    temp['rw'] = temp['ret_f']*temp['value_abs']
    r = temp.groupby('month')['rw'].sum()
    np.sqrt(12) * r.mean()/r.std()

    df = pd.read_csv('data/EtR.csv').set_index('month')
    r = df['81']
    r= r.loc[pd.to_datetime(r.index).year>=2010]
    np.sqrt(12) * r.mean()/r.std()

    temp['pos'] = temp['value']>0
    tt = temp.groupby(['month','pos'])['value'].sum().unstack()
    tt[False]+tt[True]


    turn = tot.pivot(index='permno',columns='month',values='value').T
    turn.fillna(0,inplace=True)
    (turn-turn.shift(1)).abs().sum(1)/turn.abs().sum(1)

    # Optimize pivot (transpose not needed if index/columns set correctly)
    turn = tot.pivot(index='month', columns='permno', values='value').fillna(0)

    # Calculate change
    delta = turn.diff()

    # Formula: (Sum of Abs Changes) / 2 / (Average GMV)
    # We divide by 2 to make it "One-Sided" (0 to 100% scale rather than 0 to 200%)
    # We use average GMV of t and t-1 for stability
    avg_gmv = (turn.abs().sum(axis=1) + turn.shift(1).abs().sum(axis=1)) / 2

    turnover = delta.abs().sum(axis=1) / 2 / avg_gmv
    turnover.mean()*12

    import pandas as pd
    import numpy as np

    # Ensure month is datetime
    crsp['month'] = pd.to_datetime(crsp['month'])

    # Sort to make selection reproducible
    crsp = crsp.sort_values(['month', 'permno'])

    # For each month, randomly keep half of the firms based on permno
    subset = (
        crsp
        .groupby('month', group_keys=False)
        .apply(lambda x: x.sample(frac=0.5, random_state=42))
        .reset_index(drop=True)
    )
    ret = subset.pivot(index='permno',columns='month',values='ret').fillna(0)
    ret.shape

    sh_list = []
    for i in range(1500):
        rnd_vec = np.random.uniform(-160,160,(23515, 300,100))
        result = np.einsum('ij,ijk->jk', ret.values, rnd_vec)
        sh = np.sqrt(12) * result.mean(1)/result.std(1)
        sh_list = sh_list+sh.tolist()
        print(f'Max sharpe {i}',max(sh_list))
        print(f'Mean sharpe {i}',np.mean(sh_list))

    sh = np.sqrt(12)*crsp.groupby('ticker')['ret'].mean()/crsp.groupby('ticker')['ret'].std()
    sh = sh.sort_values(ascending=False).dropna()
    sh['AAPL']