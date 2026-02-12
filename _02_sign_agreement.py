import pandas as pd
import numpy as np
import os
from _01_famous_event_time_series import load_feature_specs


# --- Container for results ---
sharpe_list = []

import matplotlib.pyplot as plt
import textwrap
import numpy as np

import matplotlib.pyplot as plt
import textwrap
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import textwrap
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import textwrap
import numpy as np
import pandas as pd


def plot_stacked_bars(df, filename='stacked_barplot.png', title=None):
    """
    Plots a stacked bar chart.
    - Skips textwrapping for lines containing LaTeX math ($).
    - Removes formatting that conflicts with math rendering.
    """
    n_rows = len(df)

    if n_rows == 0:
        print(f"Warning: DataFrame for {filename} is empty. Skipping plot.")
        return

    # Height calculation
    height_per_row = 1.2
    base_height = max(n_rows * height_per_row, 4)
    # Add explicit extra height for the title
    fig_height = base_height + (1.5 if title else 0)

    fig = plt.figure(figsize=(12, fig_height))

    # Grid Setup
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[1, 4], wspace=0.05)

    y_min = df.min().min()
    y_max = df.max().max()
    padding = (y_max - y_min) * 0.1 if (y_max != y_min) else 1.0
    y_lims = (y_min - padding, y_max + padding)

    x_vals = df.columns

    for i in range(n_rows):
        row_name = df.index[i]
        row_data = df.iloc[i]

        # --- Left Subplot: Name ---
        ax_text = fig.add_subplot(gs[i, 0])
        ax_text.axis('off')

        wrapped_name = textwrap.fill(str(row_name), width=25)

        ax_text.text(0.5, 0.5, wrapped_name,
                     ha='center', va='center',
                     transform=ax_text.transAxes,
                     fontsize=11,
                     bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", alpha=0.9))

        # --- Right Subplot: Bar Chart ---
        ax_plot = fig.add_subplot(gs[i, 1])
        ax_plot.bar(x_vals, row_data, color='#4c72b0', edgecolor='white', width=0.8)

        ax_plot.set_ylim(y_lims)
        ax_plot.axhline(0, color='black', linewidth=0.8, alpha=0.5)

        ax_plot.spines['top'].set_visible(False)
        ax_plot.spines['right'].set_visible(False)

        ax_plot.set_xticks(x_vals)
        ax_plot.tick_params(axis='x', labelsize=9)
        ax_plot.tick_params(axis='y', labelsize=8)

        if i == n_rows - 1:
            ax_plot.set_xlabel(r'$\tau$', fontsize=14)

    # --- Smart Title Handling ---
    if title:
        lines = title.split('\n')
        final_lines = []
        for line in lines:
            # If the line looks like math (contains $), DO NOT wrap it.
            if '$' in line:
                final_lines.append(line)
            else:
                # Wrap regular text
                final_lines.append(textwrap.fill(line, width=70))

        final_title = "\n".join(final_lines)

        # REMOVED fontweight='bold' to allow math parsing
        fig.suptitle(final_title, fontsize=16, y=0.98)

    top_limit = 0.90 if title else 1.0
    fig.set_constrained_layout_pads(h_pad=0.1, w_pad=0.1)
    fig.set_constrained_layout(True)

    if title:
        fig.get_layout_engine().set(rect=[0, 0, 1, top_limit])

    plt.savefig('res/bar/'+filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {filename}")

# Example Usage with your DataFrame `df`:
# plot_stacked_bars(df)

def load_sharpe_with_various_lags():
    # --- Configuration ---
    data_dir = './data'
    shifts = range(-6, 7)  # Generates integers from -6 to 6
    # 1. Loop through the file suffixes
    for k in shifts:
        file_path = f'{data_dir}/EtU_{k}.csv'

        # Check if file exists to avoid crashing if one is missing
        if os.path.exists(file_path):
            # Load data
            # Assuming 'month' is the index column based on your previous code
            df = pd.read_csv(file_path)

            if 'month' in df.columns:
                df.set_index('month', inplace=True)

            # 2. Compute Annualized Sharpe Ratio
            # Formula: sqrt(12) * mean / std
            sharpe_series = np.sqrt(12) * df.mean() / df.std()

            # Rename the series to the current shift value (e.g., "-1", "0", "6")
            sharpe_series.name = str(k)

            sharpe_list.append(sharpe_series)
        else:
            print(f"Warning: File {file_path} not found.")

    # 3. Combine all series into one DataFrame
    # axis=1 aligns them by index (feature names) and creates columns for each shift
    df_all_sharpes = pd.concat(sharpe_list, axis=1)

    # Optional: Sort columns numerically if needed (though the loop order usually handles this)
    # The columns will be strings '-6', '-5', etc.
    # If you want them sorted numerically:
    df = df_all_sharpes.reindex(columns=[str(k) for k in shifts])
    return df


if __name__ == '__main__':
    df = load_sharpe_with_various_lags()


    col_names = load_feature_specs(3)  # Load v2
    df.rename(index=lambda c: col_names.get(str(c), c), inplace=True)

    df['sort_signal'] = df['1'].abs()
    df = df.sort_values('sort_signal',ascending=False).drop(columns=['sort_signal'])

    # 1. Setup Data & Criteria
    ind = df.index == ''
    df = df.loc[~ind, :]

    # Logic definitions
    agree_on_sign = np.sign(df['0']) == np.sign(df['1'])
    large_tradable = (df['1'].abs() > 0.8)
    persistent_signal = (df['1'] - df['2']).abs() < (df['1'] / 2).abs()

    # 2. Plotting with updated "Sharpe" notation

    # --- Case 1: Disagree Sign ---
    plot_stacked_bars(
        df.loc[large_tradable & ~agree_on_sign].head(10),
        filename='1_disagree_sign.png',
        title="Sign Disagreement:\n" + r"$\mathrm{sign}(\text{Sharpe}_{\tau=0}) \neq \mathrm{sign}(\text{Sharpe}_{\tau=1})$"
    )

    # --- Case 2: Agree Sign ---
    plot_stacked_bars(
        df.loc[large_tradable & agree_on_sign].head(10),
        filename='2_agree_sign.png',
        title="Sign Agreement:\n" + r"$\mathrm{sign}(\text{Sharpe}_{\tau=0}) = \mathrm{sign}(\text{Sharpe}_{\tau=1})$"
    )

    # --- Case 3: Persistent & Agree ---
    plot_stacked_bars(
        df.loc[persistent_signal & large_tradable & agree_on_sign].head(10),
        filename='3_persistent_agree.png',
        title=r"Persistent Signal ($|\text{Sharpe}_1 - \text{Sharpe}_2| < |\text{Sharpe}_1/2|$) & Agreeing Signs\n" +
              r"($\mathrm{sign}(\text{Sharpe}_0) = \mathrm{sign}(\text{Sharpe}_1)$)"
    )

    # --- Case 4: NOT Persistent & Agree ---
    plot_stacked_bars(
        df.loc[~persistent_signal & large_tradable & agree_on_sign].head(10),
        filename='4_not_persistent_agree.png',
        title=r"Non-Persistent Signal ($|\text{Sharpe}_1 - \text{Sharpe}_2| \geq |\text{Sharpe}_1/2|$) & Agreeing Signs\n" +
              r"($\mathrm{sign}(\text{Sharpe}_0) = \mathrm{sign}(\text{Sharpe}_1)$)"
    )

    # --- Case 5: Persistent & Disagree ---
    plot_stacked_bars(
        df.loc[persistent_signal & large_tradable & ~agree_on_sign].head(10),
        filename='5_persistent_disagree.png',
        title=r"Persistent Signal ($|\text{Sharpe}_1 - \text{Sharpe}_2| < |\text{Sharpe}_1/2|$) & Conflicting Signs\n" +
              r"($\mathrm{sign}(\text{Sharpe}_0) \neq \mathrm{sign}(\text{Sharpe}_1)$)"
    )

    # --- Case 6: NOT Persistent & Disagree ---
    plot_stacked_bars(
        df.loc[~persistent_signal & large_tradable & ~agree_on_sign].head(10),
        filename='6_not_persistent_disagree.png',
        title=r"Non-Persistent Signal ($|\text{Sharpe}_1 - \text{Sharpe}_2| \geq |\text{Sharpe}_1/2|$) & Conflicting Signs\n" +
              r"($\mathrm{sign}(\text{Sharpe}_0) \neq \mathrm{sign}(\text{Sharpe}_1)$)"
    )