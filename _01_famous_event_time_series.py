import pandas as pd
import json
import numpy as np
import didipack


# --- 1. Function to load the specific JSON version ---
def load_feature_specs(version):
    # Adjust path if your script is running from root instead of scripts/ folder
    path = f'./data/features_desc_v{version}.json'

    with open(path, 'r') as f:
        return json.load(f)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


def plot_strategy_analysis(df_ret, df_weight, feature_list,
                           highlight_crisis=True,
                           highlight_russian_oil=False,
                           zoom_recent=False,
                           overlay_oil=False,
                           save_name = None):
    """
    Side-by-side plot with intelligent duplicate handling, NBER crisis shading,
    optional Russian/Oil crisis highlighting, and optional Crude Oil overlay.
    """

    # --- 1. Deduplication & Selection Logic ---
    selected_ret = {}
    selected_weight = {}
    final_sharpes = {}

    for feat in feature_list:
        if feat not in df_ret.columns or feat not in df_weight.columns:
            continue

        ret_data = df_ret[feat]
        weight_data = df_weight[feat]

        if isinstance(ret_data, pd.DataFrame):
            means = ret_data.mean()
            stds = ret_data.std().replace(0, np.inf)
            sharpes = (means / stds) * np.sqrt(12)
            safe_sharpes = np.nan_to_num(sharpes.values, nan=-np.inf)
            best_idx = np.argmax(safe_sharpes)
            s_ret = ret_data.iloc[:, best_idx]
            s_weight = weight_data.iloc[:, best_idx]
            s_sharpe = sharpes.iloc[best_idx]
        else:
            s_ret = ret_data
            s_weight = weight_data
            s_sharpe = 0 if s_ret.std() == 0 else (s_ret.mean() / s_ret.std()) * np.sqrt(12)

        selected_ret[feat] = s_ret
        selected_weight[feat] = s_weight
        final_sharpes[feat] = s_sharpe

    valid_feats = list(selected_ret.keys())
    if not valid_feats:
        print("❌ No valid features found.")
        return

    # --- 2. Setup Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    palette = sns.color_palette("tab10", n_colors=len(valid_feats))
    color_map = dict(zip(valid_feats, palette))

    # --- Crisis Definitions ---
    nber_crises = [
        ('2001-03-01', '2001-11-30'),
        ('2007-12-01', '2009-06-30'),
        ('2020-02-01', '2020-04-30')
    ]
    russian_oil_period = ('1998-08-01', '1998-11-30')

    # --- LEFT PLOT: Weights ---
    ax_w = axes[0]
    for feat in valid_feats:
        series = selected_weight[feat]
        ax_w.plot(series.index, series, color=color_map[feat], linewidth=1.5, alpha=0.8)

    ax_w.set_title("Strategy Exposure (Weights)", fontsize=14, fontweight='bold')
    ax_w.set_ylabel("Weight", fontsize=11)
    ax_w.grid(True, linestyle=':', alpha=0.3)

    # --- RIGHT PLOT: Cumulative Returns ---
    ax_r = axes[1]
    lines = []
    labels = []

    for feat in valid_feats:
        series = selected_ret[feat]
        current_vol = series.std() * np.sqrt(12)
        scaling = 0.10 / current_vol if current_vol != 0 else 0
        cum_ret = (series * scaling).cumsum()

        l, = ax_r.plot(cum_ret.index, cum_ret, color=color_map[feat], linewidth=2)
        lines.append(l)
        labels.append(f"{feat} (SR: {final_sharpes[feat]:.2f})")

    ax_r.set_title("Cumulative Returns (Sum, 10% Vol)", fontsize=14, fontweight='bold')
    ax_r.set_ylabel("Cum. Return (Scaled)", fontsize=11)
    ax_r.grid(True, linestyle=':', alpha=0.3)

    # --- NEW FEATURE: CRUDE OIL OVERLAY ---
    oil_line_handle = None

    if overlay_oil:
        try:
            # Load Data
            df_oil = pd.read_csv('./data/MCOILBRENTEU.csv')
            df_oil['observation_date'] = pd.to_datetime(df_oil['observation_date'])
            df_oil = df_oil.set_index('observation_date').sort_index()

            # Styling for the secondary axis
            oil_color = '#444444'
            oil_style = '--'
            oil_width = 2.0
            oil_alpha = 0.5

            def add_oil_axis(target_ax):
                ax_sec = target_ax.twinx()
                l, = ax_sec.plot(df_oil.index, df_oil['MCOILBRENTEU'],
                                 color=oil_color, linestyle=oil_style,
                                 linewidth=oil_width, alpha=oil_alpha, zorder=0)
                # Hide grid on secondary to avoid clutter
                ax_sec.grid(False)
                ax_sec.set_ylabel("Brent Crude ($)", fontsize=10, color=oil_color, rotation=270, labelpad=15)
                ax_sec.tick_params(axis='y', colors=oil_color)
                return l

            # Apply to both plots
            add_oil_axis(ax_w)
            oil_line_handle = add_oil_axis(ax_r)

        except FileNotFoundError:
            print("⚠️ Warning: Crude oil CSV not found at ./data/MCOILBRENTEU.csv")
        except Exception as e:
            print(f"⚠️ Warning: Could not plot crude oil: {e}")

    # --- APPLY CRISIS SHADING ---
    for ax in axes:
        if highlight_crisis:
            for start, end in nber_crises:
                ax.axvspan(pd.to_datetime(start), pd.to_datetime(end), color='grey', alpha=0.2, lw=0, zorder=0)

        if highlight_russian_oil:
            r_start, r_end = russian_oil_period
            ax.axvspan(pd.to_datetime(r_start), pd.to_datetime(r_end), color='salmon', alpha=0.2, lw=0, zorder=0)

    # --- FORMATTING & LIMITS ---

    # 1. Determine Date Limits based ONLY on Strategy Data
    all_dates = []
    for feat in valid_feats:
        all_dates.extend(selected_ret[feat].index)

    if all_dates:
        # Convert to datetime series to easily get min/max
        dt_series = pd.to_datetime(all_dates)
        start_date = dt_series.min()
        end_date = dt_series.max()

        min_year = start_date.year
        max_year = end_date.year
    else:
        # Fallback defaults
        start_date = pd.Timestamp('2000-01-01')
        end_date = pd.Timestamp.now()
        min_year = 2000
        max_year = end_date.year

    for ax in axes:
        # --- FORCE X-AXIS LIMITS ---
        # This ensures the oil data doesn't stretch the plot range
        ax.set_xlim(start_date, end_date)

        if zoom_recent:
            early_years = list(range(min_year, 2021, 5))
            recent_years = list(range(2021, max_year + 1, 1))
            custom_years = sorted(list(set(early_years + recent_years)))
            custom_ticks = [pd.Timestamp(f"{y}-01-01") for y in custom_years]

            ax.set_xticks(custom_ticks)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        else:
            year_locator = mdates.YearLocator(5)
            year_fmt = mdates.DateFormatter('%Y')
            ax.xaxis.set_major_locator(year_locator)
            ax.xaxis.set_major_formatter(year_fmt)

        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha='center')

    # --- LEGEND ---
    if oil_line_handle is not None:
        lines.append(oil_line_handle)
        labels.append("Brent Crude ($)")

    fig.legend(lines, labels,
               loc='upper center',
               bbox_to_anchor=(0.5, 0.08),
               ncol=min(len(lines), 4),
               fontsize=11,
               frameon=True, framealpha=1, edgecolor='lightgray')

    plt.tight_layout(rect=[0, 0.15, 1, 1])
    if save_name is not None:
        plt.savefig('res/bar/'+save_name)
    plt.show()



if __name__ == '__main__':
    # --- 2. Load CSVs directly with Pandas ---
    df_etr = pd.read_csv('./data/EtR.csv')
    df_etu = pd.read_csv('./data/EtU.csv')
    df_etr_weight = pd.read_csv('./data/EtR_weight.csv')
    df_etu_weight = pd.read_csv('./data/EtU_weight.csv')
    crude = pd.read_csv('./data/MCOILBRENTEU.csv')
    # --- Usage Example ---
    col_names = load_feature_specs(3)  # Load v2

    df_etu.set_index('month', inplace=True)
    df_etu.rename(columns=lambda c: col_names.get(str(c), c), inplace=True)

    df_etu_weight.set_index('month', inplace=True)
    df_etu_weight.rename(columns=lambda c: col_names.get(str(c), c), inplace=True)


    sh = np.sqrt(12)*df_etu.mean()/df_etu.std()
    print(sh.abs().sort_values())


    df_etu_weight.abs().mean().sort_values().tail(20)

    df_etu_weight.std().sort_values().tail(40)



    df_etu_weight['Tesla corporate actions and disclosures'].plot()
    high_variance_list = [
        "Tesla corporate actions and disclosures",
        "Elon Musk Twitter/Tesla deal news",
        "Chapter 11 bankruptcy and going-concern distress",
        # "Microcap listing distress financings/delistings",
        # "Bank credit quality deterioration metrics"
    ]
    second_list = [
        "Ratings-agency subprime deal downgrades",
        "Pre-crisis financial firms’ bullish headlines",
    ]
    df_etu.index = pd.to_datetime(df_etu.index)
    df_etu_weight.index = pd.to_datetime(df_etu_weight.index)
    plot_strategy_analysis(df_etu, df_etu_weight, high_variance_list,save_name='0_tesla_and_bankruptcy.png')


    internet_digital_platforms = [
        "Consumer internet platforms M&A/scale metrics",
        # "E-commerce fulfillment and logistics expansion",
        "Emerging-market e-commerce platform expansion deals",
        "Digital subscriptions and e-commerce growth",
        # "Online marketplace traffic growth and acquisitions",
        # "Social media platform regulation and privacy scrutiny",
        # "Social media content moderation enforcement",
        # "Streaming/media content launches and exclusive distribution deals",
        # "Messaging apps adding encryption, calls features",
        # "Search-related activity and search volume",
        # "Visual search and multimodal media features",
        "Cybersecurity breaches and unauthorized access incidents",
    ]

    plot_strategy_analysis(df_etu, df_etu_weight, internet_digital_platforms,save_name='0_internet.png')
    # plot_strategy_analysis(df_etu, df_etu_weight, bubble_signals_financial_metrics)


    likely_2008_signals = [
        'Asset-backed securitization ratings and issuance',
        # 'Fannie Mae and Freddie Mac bill auctions',
        'Systemic financial crisis contagion risk',
        'Credit default swap spread movements',
        'Ratings-agency subprime deal downgrades'
    ]
    plot_strategy_analysis(df_etu, df_etu_weight, likely_2008_signals,save_name='0_Crisis2008.png')



    likely_2008_signals = [
        'Asset-backed securitization ratings and issuance',
        # 'Fannie Mae and Freddie Mac bill auctions',
        'Systemic financial crisis contagion risk',
        'Credit default swap spread movements',
        'Ratings-agency subprime deal downgrades'
    ]

    covid_impact_signals = [
        "COVID-19 variants and vaccine boosters",
        "Natural disasters/COVID disrupting operations supply chains",
        "UK government COVID response announcements",
        "COVID-19 business impact disclosures",
        "COVID-driven at-home demand surge",
        "Force majeure and operational shutdown notices",
        "Supply disruptions/constraints boosting prices and margins",
        "Withdrawing guidance amid COVID uncertainty",
        "Corporate COVID-19 response: PPE, testing, vaccines",
        "COVID-19 demand shock revenue declines",
        "COVID-19 vaccine regulatory authorizations",
        "COVID-19 SARS‑CoV‑2 tests/vaccines updates",
        "Company guidance/updates on business impact",
        "Operational/regulatory incident or safety notice",
        "Remote-work feasibility and cost flexibility",
        "Supply chain disruptions and labor shortages",
        "COVID-19 antiviral and antibody therapies",
        "Corporate return-to-office and vaccine mandates",
        "COVID-19 vaccine development and approvals",
        "COVID-19 emergency authorizations and recalls",
        "Phased reopening after COVID lockdowns",
        "Neutralizing antibody vaccine efficacy studies",
        "COVID-era government relief funding (CARES/PPP/PSP)",
        "COVID-19 driven business disruption risk",
        "Event cancellations or delays (COVID/weather)",
        "Pediatric COVID vaccine approvals/trials",
        "Monoclonal antibody COVID therapies updates",
        "Product-specific regulatory/availability announcements (incl. COVID variants)",
        "COVID-related restrictions and reopening guidance",
        "COVID-19 diagnostic testing capacity updates",
        "Vaccine clinical trials and approvals",
        "Vaccine adverse event risk updates",
        "Cruise sailings and events cancellations/postponements",
        "Travel and mobility demand recovery",
        "Resumption after temporary suspension shutdown",
        "Temporary suspensions, furloughs, and cost cuts",
        "Robotic surgery approvals, contactless pickup/delivery"
    ]
    df_etu_weight[covid_impact_signals].abs().mean().sort_values().tail(12)
    covid_short_list =[
        'COVID-19 vaccine regulatory authorizations',
        'COVID-era government relief funding (CARES/PPP/PSP)',
        'Corporate COVID-19 response: PPE, testing, vaccines',
        'Corporate return-to-office and vaccine mandates'

    ]
    plot_strategy_analysis(df_etu, df_etu_weight, covid_short_list,save_name='0_CrisisCOVID')

    oil_crisis_signals = [
        "U.S. shale drilling and rig activity",
        "Russian state energy policy and sanctions",
        "Oil & gas E&P capital plans and M&A",
        "Corporate suspension/exit from Russia operations",
        "Geopolitical conflict escalation risk (trade/sanctions/war)",
        "Refinery outages and oil strikes disrupting supply",
        "Commodity market supply-demand balance (deficit/surplus) forecasts",
        "Risk-on/off macro shocks driving Treasuries/commodities",
        "Oil and gas well drilling counts",
        "Offshore oilfield services finance deals",
        "Latin American mining/oil operations news",
        "Oil and gas production/reserves metrics",
        "Oil & gas production volumes/guidance updates",
        "Russian government regulation/crackdowns on corporations",
        "Russian government tech crackdown and sanctions retaliation",
        "Russia/Iran-linked energy and arms sanctions risk",
        "Russian pipeline energy supply disruptions and negotiations",
        "OPEC+ oil production cuts policy",
        "Realized and forecasted oil prices",
        "Nation-state cyberattacks and malware campaigns",
        "LNG tanker shipping movements to Europe",
        "Energy sector corporate deals news",
        "Military defense procurement contracts and upgrades",
        "U.S. government defense contract awards",
        "Refinery unit shutdowns and restarts",
        "Oilfield services and upstream operations activity",
        "Global commodity export demand from Asia (China/India)",
        "Supply disruptions/constraints boosting prices and margins",
        "Strong dollar foreign exchange headwinds",
        "Rising input costs and FX headwinds"
    ]
    oil_crisis_signals = [x for x in oil_crisis_signals if x in df_etu_weight.columns]

    df_etu_weight[oil_crisis_signals].abs().mean().sort_values().tail(12)
    df_etu_weight[oil_crisis_signals].abs().mean().sort_values().tail(4).index.tolist()
    oil_short_list =[
        'Latin American mining/oil operations news',
         'U.S. shale drilling and rig activity',
         'Oil & gas E&P capital plans and M&A',
         'Refinery unit shutdowns and restarts'
    ]
    plot_strategy_analysis(df_etu, df_etu_weight, oil_short_list,highlight_crisis=False,overlay_oil=True,save_name='0_oil_signal')

    str_prompt = ""
    for c in df_etu_weight.columns:
        str_prompt += c + " \n"
    import pyperclip
    pyperclip.copy(str_prompt)
    # Run the plot
    # plot_scaled_performance(df_etu, winners_examples+ noise_losers_examples)





    # # 1. Setup the figure and the first axis (Left Y-Axis)
    # fig, ax1 = plt.subplots(figsize=(10, 6))
    # ind_weights = (df_etu_weight.index.year>=2019) & (df_etu_weight.index.year<=2021)
    # ind_etu = (df_etu.index.year >= 2019) & (df_etu.index.year <= 2021)
    # df_etu_weight = df_etu_weight.loc[ind_weights]
    # df_etu = df_etu.loc[ind_etu]
    # # Plot Weights on ax1
    # color1 = 'tab:blue'
    # ax1.plot(df_etu_weight[c].index, df_etu_weight[c], color=color1, label='Weights')
    # ax1.set_ylabel('Weights', color=color1, fontsize=12)
    # ax1.tick_params(axis='y', labelcolor=color1)
    #
    # # 2. Create the second axis sharing the same x-axis (Right Y-Axis)
    # ax2 = ax1.twinx()
    #
    # # Plot Cumulative Returns on ax2
    # color2 = 'tab:orange'
    # ax2.plot(df_etu[c].index, df_etu[c].cumsum(), color=color2, label='CumRet')
    # ax2.set_ylabel('Cumulative Return', color=color2, fontsize=12)
    # ax2.tick_params(axis='y', labelcolor=color2)
    #
    # # 3. Add a combined legend (optional but recommended)
    # lines_1, labels_1 = ax1.get_legend_handles_labels()
    # lines_2, labels_2 = ax2.get_legend_handles_labels()
    # ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    #
    # plt.title(f"Analysis for {c}")
    # plt.show()