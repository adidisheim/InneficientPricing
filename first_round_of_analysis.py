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


def analyze_duplicate_groups(df):
    """
    Analyzes groups of columns with identical names.
    Returns a DataFrame with count, avg correlation, and Sharpe stats per group.
    """
    # 1. Identify names that appear more than once
    dup_names = df.columns[df.columns.duplicated()].unique()

    stats_list = []

    for name in dup_names:
        # Select all columns with this specific name
        subset = df[name]

        # --- A. Correlation Analysis ---
        # Correlation matrix (N x N)
        corr_matrix = subset.corr().values

        # Extract unique off-diagonal correlations (upper triangle, k=1)
        upper_tri_values = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
        avg_corr = np.nanmean(upper_tri_values)

        # --- B. Sharpe Ratio Analysis (Annualized) ---
        # Sharpe = (Mean / Std) * sqrt(12)
        # We calculate it for every column in the group individually first
        sharpes = (subset.mean() / subset.std()) * np.sqrt(12)

        stats_list.append({
            'group_name': name,
            'count': subset.shape[1],
            'avg_corr': avg_corr,
            'avg_sharpe': sharpes.mean(),
            'max_sharpe': sharpes.max()
        })

    # 2. Return sorted DataFrame
    return pd.DataFrame(stats_list).sort_values('avg_sharpe', ascending=False)


def analyze_structural_break(df, crisis_start='2008-09-01', crisis_end='2009-03-31'):
    # --- FIX: Force Index to Datetime ---
    if not np.issubdtype(df.index.dtype, np.datetime64):
        df.index = pd.to_datetime(df.index)

    # Convert cutoffs to datetime
    c_start = pd.to_datetime(crisis_start)
    c_end = pd.to_datetime(crisis_end)

    # 1. Slice the Data (Excluding the gap)
    df_pre = df.loc[df.index < c_start]
    df_post = df.loc[df.index > c_end]

    # ... rest of the code remains the same ...

    # 2. Calculate Stats
    mu_pre = df_pre.mean()
    sig_pre = df_pre.std()
    sharpe_pre = (mu_pre / sig_pre) * np.sqrt(12)

    mu_post = df_post.mean()
    sig_post = df_post.std()
    sharpe_post = (mu_post / sig_post) * np.sqrt(12)

    stats = pd.DataFrame({
        'Sharpe_Pre': sharpe_pre,
        'Sharpe_Post': sharpe_post,
        'Mean_Pre': mu_pre,
        'Mean_Post': mu_post
    })

    stats['Diff'] = stats['Sharpe_Post'] - stats['Sharpe_Pre']

    return stats.dropna().sort_values('Diff')


import pandas as pd
import numpy as np
import pyperclip

import pandas as pd
import numpy as np
import pyperclip


import matplotlib.pyplot as plt
import seaborn as sns


def plot_scaled_performance(df, all_features):
    """
    Plots cumulative returns of selected strategies, scaled to 10% annual volatility.
    """


    # Check which features actually exist in the DataFrame
    valid_features = [f for f in all_features if f in df.columns]
    missing = set(all_features) - set(valid_features)
    if missing:
        print(f"⚠️ Warning: These features were not found in the DataFrame:\n{missing}")

    # Select data
    subset = df[valid_features].copy()

    # --- Standardization Logic ---
    # Target Volatility = 10% (0.10)
    # Current Annual Vol = Std * sqrt(12)
    # Scaling Factor = Target / Current
    target_vol = 0.10
    current_vols = subset.std() * np.sqrt(12)
    scaling_factors = target_vol / current_vols

    # Apply scaling
    subset_scaled = subset * scaling_factors

    # Calculate Cumulative Returns (Summing log returns or compounding simple returns)
    # Assuming simple monthly returns here:
    cum_returns = subset_scaled.cumsum()

    # Calculate Sharpe for Legend
    sharpes = (subset.mean() / subset.std()) * np.sqrt(12)

    # --- Plotting ---
    plt.figure(figsize=(12, 7))

    # Plot Winners (Solid lines)
    for feat in all_features:
        if feat in subset.columns:
            s_val = sharpes[feat]
            plt.plot(cum_returns.index, cum_returns[feat],
                     label=f"{feat} (SR: {s_val:.2f})", linewidth=2.5)


    plt.title("Cumulative Returns (Scaled to 10% Ann. Volatility)", fontsize=14)
    plt.ylabel("Cumulative Return", fontsize=12)
    plt.xlabel("Date", fontsize=12)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()

def copy_sharpe_analysis_prompt(df, x_low=0.2, x_high=0.8):
    """
    Calculates Sharpe ratios, filters for High Signal vs. Noise, and copies
    a vertically formatted prompt with values to the clipboard.
    """
    # 1. Calculate Annualized Sharpe
    sharpe = ((df.mean() / df.std()) * np.sqrt(12)).abs()

    # 2. Filter and Format the Lists

    # Helper to format list: "1.25 - Feature Name"
    def format_list(series):
        # Sort by Sharpe (descending for positive, ascending for negative if needed)
        sorted_s = series.sort_values(ascending=False)
        return '\n'.join([f"{val:.2f} - {name}" for name, val in sorted_s.items()])

    # Group A: High Signal (Sharpe > x_high)
    high_signal = sharpe[sharpe > x_high]
    list_high = format_list(high_signal)

    # Group B: Noise (Absolute Sharpe < x_low)
    noise = sharpe[abs(sharpe) < x_low]
    list_noise = format_list(noise)

    # 3. Construct the LLM Prompt
    prompt_text = (
        f"I am analyzing a dataset of trading signals based on financial text data. "
        f"I have separated the features into 'High Signal' (useful) and 'Noise' (not useful) based on their annualized Sharpe ratios.\n\n"

        f"### GROUP A: High Signal Features (Sharpe > {x_high})\n"
        f"These features generated strong risk-adjusted returns:\n"
        f"{list_high}\n\n"

        f"### GROUP B: Noise Features (Absolute Sharpe < {x_low})\n"
        f"These features had near-zero predictive power (Sharpe close to 0):\n"
        f"{list_noise}\n\n"

        f"### TASK:\n"
        f"Compare and contrast the *semantic themes* of Group A vs Group B. "
        f"What characterizes the text features that work (Group A) versus the ones that fail (Group B)? "
        f"Are there specific topics, accounting metrics, or types of corporate language that consistently appear in one group but not the other?"
    )

    # 4. Copy to Clipboard
    try:
        pyperclip.copy(prompt_text)
        print(f"✅ Success! Prompt copied to clipboard.")
        print(f"Stats: {len(high_signal)} High Signal features | {len(noise)} Noise features.")
    except Exception as e:
        print(f"❌ Error copying to clipboard: {e}")
        # Print a preview if copy fails
        print("\n--- Preview ---\n" + prompt_text[:500] + "...")


import pandas as pd
import numpy as np
import pyperclip


def copy_orthogonal_strategy_prompt(df, x_low=0.2, x_high=0.8):
    """
    Generates a prompt to analyze LLM-based news signals (monthly, orthogonalized).
    Copies the formatted prompt to the clipboard.
    """
    # 1. Calculate Annualized Sharpe
    sharpe = ((df.mean() / df.std()) * np.sqrt(12)).abs()

    # 2. Filter Lists
    # High Signal: Strong positive Sharpe
    high_signal = sharpe[abs(sharpe) > x_high].sort_values(ascending=False)

    # Low Signal / Noise: Absolute Sharpe close to 0
    low_signal = sharpe[abs(sharpe) < x_low].sort_values(ascending=True)  # Sort by most negative/smallest

    # Helper to format list: "1.25 - Feature Name"
    def format_list(series):
        return '\n'.join([f"{val:.2f} - {name}" for name, val in series.items()])

    list_high = format_list(high_signal)
    list_low = format_list(low_signal)

    # 3. Construct the Specific "LLM Strategy" Prompt
    prompt_text = (
        f"I am evaluating a set of trading signals generated by an LLM reading financial news. "
        f"The strategy trades at a monthly frequency. "
        f"Crucially, all embeddings were orthogonalized with respect to known risk factors (Market, HML, SMB, Momentum, etc.) before trading. "
        f"Therefore, any remaining signal should represent pure 'alpha' from the textual news content.\n\n"

        f"Below are two lists of features:\n"
        f"1. **WINNERS (Sharpe > {x_high})**: These consistently generated alpha.\n"
        f"2. **NOISE/LOSERS (Abs Sharpe < {x_low})**: These failed to predict returns.\n\n"

        f"### LIST A: WINNERS (High Sharpe)\n"
        f"{list_high}\n\n"

        f"### LIST B: NOISE/LOSERS (Low Sharpe)\n"
        f"{list_low}\n\n"

        f"### TASK:\n"
        f"Select 3-5 specific examples from the 'Winners' list that make fundamental financial sense for a monthly news strategy. "
        f"Explain *why* these specific news topics (e.g., unexpected earnings guidance, lawsuits, specific corporate actions) would contain persistent alpha that isn't arbitraged away instantly or captured by standard factors.\n\n"

        f"Conversely, select 3-5 examples from the 'Noise' list that logically *should* fail. "
        f"Explain why these topics (e.g., generic PR, macro-economic fluff, backward-looking statements) likely contain no predictive information for future stock returns."
        f"Also include in two separate codebox python lists with the name of your examples."
    )

    # 4. Copy to Clipboard
    try:
        pyperclip.copy(prompt_text)
        print("✅ Prompt copied to clipboard!")
        print(f"   Winners: {len(high_signal)} | Noise/Losers: {len(low_signal)}")
    except Exception as e:
        print(f"❌ Error copying to clipboard: {e}")
        print("\n--- Prompt Preview ---\n" + prompt_text[:500] + "...")




if __name__ == '__main__':
    # --- 2. Load CSVs directly with Pandas ---
    df_etr = pd.read_csv('./data/EtR.csv')
    df_etu = pd.read_csv('./data/EtU.csv')
    df_etr_weight = pd.read_csv('./data/EtR_weight.csv')
    df_etu_weight = pd.read_csv('./data/EtU_weight.csv')
    # --- Usage Example ---
    col_names = load_feature_specs(3)  # Load v2

    df_etu.set_index('month', inplace=True)
    df_etu.rename(columns=lambda c: col_names.get(str(c), c), inplace=True)

    df_etu_weight.set_index('month', inplace=True)
    df_etu_weight.rename(columns=lambda c: col_names.get(str(c), c), inplace=True)


    df_etu.columns.duplicated().sum()


    # --- Usage ---
    df_analysis = analyze_duplicate_groups(df_etu)



    # --- Usage ---
    df_break = analyze_structural_break(df_etu)

    print(f"\n{'=' * 40}\nSTRATEGIES THAT BROKE (Largest Decline)\n{'=' * 40}")
    print(df_break.head(10)[['Sharpe_Pre', 'Sharpe_Post', 'Diff']])

    print(f"\n{'=' * 40}\nNEW WINNERS (Largest Improvement)\n{'=' * 40}")
    print(df_break.tail(10)[['Sharpe_Pre', 'Sharpe_Post', 'Diff']])

    # --- Usage ---
    # Adjust thresholds as needed (e.g., Sharpe < 0.2 is noise, Sharpe > 1.0 is great)
    copy_sharpe_analysis_prompt(df_etu, x_low=0.002, x_high=1.0)


    # --- Usage ---
    # Adjust thresholds: e.g., Winners > 0.8 Sharpe, Noise < 0.2 Sharpe
    copy_orthogonal_strategy_prompt(df_etu, x_low=0.002, x_high=1.0)

    sh = np.sqrt(12)*df_etu.mean()/df_etu.std()
    print(sh.abs().sort_values())

    winners_examples = [
        "Strategic alternatives and financial restructuring",
        "Company financial guidance and outlook statements",
        "Cybersecurity breaches and unauthorized access incidents",
        "Chapter 11 bankruptcy and going-concern distress"
    ]

    noise_losers_examples = [
        "Securities fraud class action lawsuits",
        "Political/regulatory shocks: Brexit, elections, tax reform",
        "“First and only” product approvals launches",
        "Patent infringement and antitrust legal actions"
    ]
    df_etu[winners_examples].corr()

    df_etu_weight.abs()



    # Run the plot
    # plot_scaled_performance(df_etu, winners_examples+ noise_losers_examples)




