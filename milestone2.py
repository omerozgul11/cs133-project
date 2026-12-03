# Student submission for Milestone 2
# Authors: Arav Bhatt, Omer Ozgul
# Milestone 2 written by Omer Ozgul

"""
STATIC VISUALIZATION STORY
Question: What drives median house value in California (1990)?

The five charts are meant to be read in order:
1. What do house values look like?          -> histogram (skew + $500,001 cap)
2. What is the strongest single factor?     -> income vs. value scatter
3. Does location matter too?                -> box plot by ocean proximity
4. Where are the expensive areas?           -> map of block groups
5. How do all the variables relate?         -> correlation heatmap

Run from the project folder:  python milestone2.py
Charts are saved to figures/ as PNG files.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df_clean = pd.read_csv('data/housing_clean.csv')
os.makedirs('figures', exist_ok=True)

# Set colorblind-friendly palette
colors = sns.color_palette("colorblind")
sns.set_theme(style="whitegrid", font_scale=1.1)

capped = df_clean['value_capped'] == 1
n_capped = capped.sum()

# ---------------------------------------------------------------
# Chart 1: Distribution of median house value (histogram)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(df_clean['median_house_value'] / 1000, bins=50, color=colors[0], edgecolor='white')
ax.axvline(df_clean['median_house_value'].median() / 1000, color='black', linestyle='--', linewidth=2,
           label=f"Median: ${df_clean['median_house_value'].median():,.0f}")
ax.axvline(df_clean['median_house_value'].mean() / 1000, color=colors[1], linestyle=':', linewidth=2.5,
           label=f"Mean: ${df_clean['median_house_value'].mean():,.0f}")
ax.annotate(f"{n_capped} block groups capped\nat $500,001 (4.7%)",
            xy=(500, n_capped), xytext=(330, 950),
            arrowprops=dict(arrowstyle='->', color='black'), fontsize=11)
ax.set_title('Distribution of Median House Value (California, 1990)')
ax.set_xlabel('Median house value ($ thousands)')
ax.set_ylabel('Number of block groups')
ax.legend()
plt.tight_layout()
plt.savefig('figures/chart1_value_distribution.png', dpi=200)
plt.close()

# ---------------------------------------------------------------
# Chart 2: Median income vs. median house value (scatter + trend line)
# ---------------------------------------------------------------
r = df_clean['median_income'].corr(df_clean['median_house_value'])
slope, intercept = np.polyfit(df_clean['income_usd'] / 1000, df_clean['median_house_value'] / 1000, 1)
x_line = np.linspace(0, 150, 100)

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df_clean.loc[~capped, 'income_usd'] / 1000, df_clean.loc[~capped, 'median_house_value'] / 1000,
           s=6, alpha=0.15, color=colors[0], label='Block group')
ax.scatter(df_clean.loc[capped, 'income_usd'] / 1000, df_clean.loc[capped, 'median_house_value'] / 1000,
           s=8, alpha=0.4, color=colors[3], marker='^', label='Capped at $500,001')
ax.plot(x_line, slope * x_line + intercept, color='black', linewidth=2.5,
        label=f'Trend line (r = {r:.2f}, r² = {r ** 2:.2f})')
ax.set_title('Higher-Income Areas Have Higher House Values')
ax.set_xlabel('Median household income ($ thousands)')
ax.set_ylabel('Median house value ($ thousands)')
ax.set_xlim(0, 155)
ax.set_ylim(0, 520)
ax.legend(loc='lower right', markerscale=3)
plt.tight_layout()
plt.savefig('figures/chart2_income_vs_value.png', dpi=200)
plt.close()

# ---------------------------------------------------------------
# Chart 3: House value by ocean proximity (box plot)
# ISLAND excluded (only 5 rows)
# ---------------------------------------------------------------
no_island = df_clean[df_clean['ocean_proximity'] != 'ISLAND']
order = (no_island.groupby('ocean_proximity')['median_house_value']
         .median().sort_values().index.tolist())
counts = no_island['ocean_proximity'].value_counts()

fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(data=no_island, x='ocean_proximity', y='median_house_value', order=order,
            hue='ocean_proximity', hue_order=order, palette='colorblind', legend=False,
            ax=ax, flierprops=dict(markersize=2, alpha=0.3))
for i, group in enumerate(order):
    med = no_island.loc[no_island['ocean_proximity'] == group, 'median_house_value'].median()
    ax.text(i, med + 8000, f"${med / 1000:,.0f}k", ha='center', fontsize=11, fontweight='bold')
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"{g}\n(n = {counts[g]:,})" for g in order])
ax.set_title('Inland Areas Are Worth Less Than Half of Coastal Areas')
ax.set_xlabel('Ocean proximity')
ax.set_ylabel('Median house value ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v / 1000:,.0f}k'))
plt.tight_layout()
plt.savefig('figures/chart3_value_by_location.png', dpi=200)
plt.close()

# ---------------------------------------------------------------
# Chart 4: Geographic map of house values (longitude/latitude scatter)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 9))
# sort so expensive points are drawn on top
map_df = df_clean.sort_values('median_house_value')
points = ax.scatter(map_df['longitude'], map_df['latitude'], c=map_df['median_house_value'] / 1000,
                    cmap='viridis', s=4, alpha=0.7)
cbar = plt.colorbar(points, ax=ax, shrink=0.8)
cbar.set_label('Median house value ($ thousands)')
for city, lon, lat in [('San Francisco', -122.42, 37.77), ('Los Angeles', -118.24, 34.05),
                       ('San Diego', -117.16, 32.72), ('Sacramento', -121.49, 38.58),
                       ('Fresno', -119.79, 36.74)]:
    ax.annotate(city, xy=(lon, lat), xytext=(lon + 1.0, lat + 0.5), fontsize=11,
                arrowprops=dict(arrowstyle='-', color='black'),
                bbox=dict(boxstyle='round', fc='white', alpha=0.8))
ax.set_title('Expensive Areas Cluster Along the Coast')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('figures/chart4_geographic_map.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# Chart 5: Correlation matrix (heatmap)
# ---------------------------------------------------------------
corr_cols = ['median_house_value', 'income_usd', 'housing_median_age', 'rooms_per_household',
             'bedrooms_per_room', 'population_per_household', 'latitude', 'longitude']
labels = ['House value', 'Income', 'House age', 'Rooms/household',
          'Bedrooms/room', 'People/household', 'Latitude', 'Longitude']
# Spearman because several columns are heavily skewed
corr = df_clean[corr_cols].corr(method='spearman')
# lower triangle only, without the diagonal (always 1.00)
plot_corr = corr.iloc[1:, :-1]
mask = np.triu(np.ones_like(plot_corr, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(plot_corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0,
            xticklabels=labels[:-1], yticklabels=labels[1:], square=True, linewidths=0.5,
            cbar_kws={'label': 'Spearman correlation'}, ax=ax)
ax.grid(False)
ax.set_title('Income Has the Strongest Link to House Value (Spearman ρ)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/chart5_correlation_heatmap.png', dpi=200)
plt.close()

print("Saved 5 charts to figures/")
print("Median value by location:")
print(no_island.groupby('ocean_proximity')['median_house_value'].median().sort_values())
print("\nSpearman correlation with house value:")
print(corr['median_house_value'].drop('median_house_value').sort_values().round(3))

"""
DESIGN RATIONALE:
1. Histogram (house value) - shows the shape of the target variable. The
   dashed median and dotted mean lines show the right skew, and the arrow
   points out the spike at $500,001, which is the data cap, not a real
   cluster of identical homes.
2. Scatter plot with trend line (income vs. value) - the best chart for two
   numeric variables. With 20,640 points we used small, transparent points
   so dense areas look darker. Capped rows are a different color and shape
   so the flat line at the top is clearly the cap.
3. Box plot (value by ocean proximity) - compares medians, spread and
   outliers across groups in one view. Groups are sorted by median and the
   median and group size are written on the chart. ISLAND (5 rows) is left
   out because a box of 5 points is misleading.
4. Map (longitude/latitude scatter) - location is spatial, so a map shows
   the coastal pattern much better than a table. City labels help the
   reader find their way. Points are drawn cheapest-first so the expensive
   coastal areas are not hidden underneath.
5. Heatmap (correlation matrix) - summarizes all pairwise relationships in
   one chart. Only the lower triangle is shown (the upper half is a
   duplicate and the diagonal is always 1). Spearman was used because several columns are very skewed.

ACCESSIBILITY NOTES:
- Seaborn "colorblind" palette for categories; viridis (map) is
  perceptually uniform and readable with color-vision deficiency and in
  grayscale; RdBu (heatmap) is a colorblind-safe diverging palette.
- Color is never the only cue: chart 2 uses shape (triangle vs. circle)
  for capped rows, chart 1 uses line style (dashed vs. dotted) for median
  vs. mean, chart 3 has text labels, chart 5 prints the numbers in cells.
- Every chart has a title that states the finding, labelled axes with
  units ($ thousands), and font size >= 11.

BIAS CRITIQUE (what could be misleading):
- The $500,001 cap squashes the top of charts 1, 2 and 4. The most
  expensive areas are really worth more, so the coastal gap and the income
  relationship look SMALLER than they are.
- Chart 2: even with transparency, 20,640 points overlap, so the dense
  middle is hard to read. The straight trend line also ignores the cap and
  curves in the data.
- Chart 3: box plots hide group size and the shape within the box (we
  added n labels to help). The y-axis starts at $0, so differences are not
  exaggerated.
- Chart 4: a map makes location look like the cause, but coastal areas
  also differ in jobs, income and density. Dense cities (LA, Bay Area) have
  many overlapping points, while large rural block groups look sparse.
- Chart 5: correlation only measures monotonic relationships and says
  nothing about cause. Latitude/longitude correlations are weak even though
  the map shows location clearly matters - the pattern is not a straight line.
- Histogram bin count (50) changes how the shape looks; we checked 30 and
  100 bins and the skew and cap spike appear in both.
- All data is from 1990 block-group aggregates: charts describe
  neighborhoods in 1990, not individual homes today.
"""
