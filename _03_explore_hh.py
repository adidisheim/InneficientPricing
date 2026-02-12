import pandas as pd
import numpy as np
import os
from _01_famous_event_time_series import load_feature_specs
from _02_sign_agreement import load_feature_specs, load_sharpe_with_various_lags
from _02_sign_agreement import plot_stacked_bars

from matplotlib import pyplot as plt




if __name__ == '__main__':
    # select the top K++
    etu_weights = pd.read_csv('data/EtU_weight.csv').set_index('month')
    etu = pd.read_csv('data/EtU_1.csv').set_index('month')
    # etu = pd.read_csv('data/EtR.csv').set_index('month')
    hh = pd.read_csv('data/hhi_by_month.csv').set_index('month')
    sh = np.sqrt(12)*etu.mean()/etu.std()

    plt.scatter(hh.max(),sh.abs())
    plt.tight_layout()
    plt.show()

    sh.idxmax()
    hh['81'].max()






    # list_to_keep = list((np.sqrt(12)*etu.mean()/etu.std()).abs().sort_values(ascending=False).head(30).index)

    col_names = load_feature_specs(3)  # Load v2
    etu.rename(columns=lambda c: col_names.get(str(c), c), inplace=True)
