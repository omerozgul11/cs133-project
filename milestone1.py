# Student submission for Milestone 1
# Authors: Arav Bhatt, Omer Ozgul

# 1. Cleaning decisions
"""
CLEANING DECISIONS:
1. Imputed 207 missing 'total_bedrooms' values (1.0%) using the median
   bedrooms-to-rooms ratio (0.2032) multiplied by that row's 'total_rooms'.
   - Why: bedrooms scale with the size of the block group. A single overall
     median (435) would give a tiny block group and a huge one the same number
     of bedrooms. The bedrooms/rooms ratio is very stable (IQR 0.18 - 0.24),
     so ratio x rooms is a much better estimate.
   - Only 1% of rows are affected, so dropping them would also be acceptable,
     but imputing keeps all 20,640 block groups.
2. Kept the capped values (median_house_value = $500,001, housing_median_age
   = 52, median_income = 15.0001) and added a flag column 'value_capped'.
   - Why: these are real neighborhoods (mostly expensive coastal areas).
     Dropping 965 rows would remove most of the wealthiest areas and bias the
     analysis downward. The flag lets later milestones filter or test them.
3. Kept outliers in total_rooms, total_bedrooms, population, households.
   - Why: they are very large block groups, not data entry errors (rooms,
     bedrooms, households and population are all large together).
4. Added per-household ratio columns:
   - rooms_per_household = total_rooms / households
   - bedrooms_per_room   = total_bedrooms / total_rooms
   - population_per_household = population / households
   - Why: raw totals mostly measure block size. Ratios describe the housing
     itself and are more comparable across block groups.
5. Added 'income_usd' = median_income * 10,000.
   - Why: median_income is stored in tens of thousands of dollars, which is
     easy to misread. The original column is kept for reference.
6. Converted 'ocean_proximity' to a categorical type. Kept the 5 'ISLAND' rows
   in the cleaned data, but excluded them from group comparison tests because
   5 rows are too few for a reliable group mean.
7. Removed no duplicate rows (there are none).
"""

# 2. Load and clean
import pandas as pd
import numpy as np
from scipy import stats

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)


def fmt_p(p):
    """Format a p-value; very small values underflow to 0, so report p < 0.001."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.4f}"

df = pd.read_csv('data/housing.csv')
df_clean = df.copy()

# Decision 1: impute total_bedrooms using the bedrooms/rooms ratio
bedroom_ratio = (df_clean['total_bedrooms'] / df_clean['total_rooms']).median()
missing_mask = df_clean['total_bedrooms'].isna()
df_clean.loc[missing_mask, 'total_bedrooms'] = (
    df_clean.loc[missing_mask, 'total_rooms'] * bedroom_ratio
).round()
print(f"Median bedrooms/rooms ratio: {bedroom_ratio:.4f}")
print(f"Imputed total_bedrooms for {missing_mask.sum()} rows")

# Decision 2: flag capped house values
df_clean['value_capped'] = (df_clean['median_house_value'] >= 500001).astype(int)

# Decision 4: per-household ratios
df_clean['rooms_per_household'] = df_clean['total_rooms'] / df_clean['households']
df_clean['bedrooms_per_room'] = df_clean['total_bedrooms'] / df_clean['total_rooms']
df_clean['population_per_household'] = df_clean['population'] / df_clean['households']

# Decision 5: income in dollars
df_clean['income_usd'] = df_clean['median_income'] * 10000

# Decision 6: categorical type
df_clean['ocean_proximity'] = df_clean['ocean_proximity'].astype('category')

# Check results
print(f"\nRemaining missing values: {df_clean.isnull().sum().sum()}")
print(f"Duplicates: {df_clean.duplicated().sum()}")
print(f"Cleaned shape: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")

df_clean.to_csv('data/housing_clean.csv', index=False)
print("Saved cleaned data to data/housing_clean.csv")

# 3. Descriptive statistics
print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
desc_cols = ['median_house_value', 'income_usd', 'housing_median_age',
             'rooms_per_household', 'bedrooms_per_room',
             'population_per_household']
desc = df_clean[desc_cols].describe().T
desc['median'] = df_clean[desc_cols].median()
desc['skew'] = df_clean[desc_cols].skew()
print(desc[['mean', 'median', 'std', 'min', 'max', 'skew']].round(2))

print("\nMedian house value by ocean proximity:")
print(df_clean.groupby('ocean_proximity', observed=True)['median_house_value']
      .agg(['count', 'mean', 'median', 'std']).round(0))

print("\nCorrelation with median_house_value:")
print(df_clean.select_dtypes(include=np.number).corr()['median_house_value']
      .drop('median_house_value').sort_values(ascending=False).round(3))

# 4. Inferential analysis
print("\n" + "=" * 60)
print("INFERENTIAL ANALYSIS")
print("=" * 60)

# Test 1: One-way ANOVA -- does house value differ by ocean proximity?
# (ISLAND excluded: only 5 rows)
groups = [g['median_house_value'].values
          for name, g in df_clean.groupby('ocean_proximity', observed=True)
          if name != 'ISLAND']
f_stat, p_anova = stats.f_oneway(*groups)
# Kruskal-Wallis as a check, since house values are skewed (not normal)
h_stat, p_kw = stats.kruskal(*groups)
print("\nTest 1: ANOVA -- house value across ocean proximity groups")
all_vals = np.concatenate(groups)
ss_between = sum(len(g) * (g.mean() - all_vals.mean()) ** 2 for g in groups)
ss_total = ((all_vals - all_vals.mean()) ** 2).sum()
eta_sq = ss_between / ss_total
print(f"F-statistic: {f_stat:.2f}, {fmt_p(p_anova)}, eta-squared = {eta_sq:.3f}")
print(f"Kruskal-Wallis (non-parametric check): H = {h_stat:.2f}, {fmt_p(p_kw)}")
print(f"Conclusion: {'Significant' if p_anova < 0.05 else 'Not significant'} difference")

# Test 2: Welch's t-test -- inland vs. coastal (all non-inland, non-island)
inland = df_clean[df_clean['ocean_proximity'] == 'INLAND']['median_house_value']
coastal = df_clean[~df_clean['ocean_proximity'].isin(['INLAND', 'ISLAND'])]['median_house_value']
t_stat, p_t = stats.ttest_ind(coastal, inland, equal_var=False)
diff = coastal.mean() - inland.mean()
se = np.sqrt(coastal.var() / len(coastal) + inland.var() / len(inland))
print("\nTest 2: Welch's t-test -- coastal vs. inland house value")
print(f"Coastal average value: ${coastal.mean():,.0f} (n = {len(coastal)})")
print(f"Inland average value:  ${inland.mean():,.0f} (n = {len(inland)})")
print(f"Difference: ${diff:,.0f} (95% CI: ${diff - 1.96 * se:,.0f} to ${diff + 1.96 * se:,.0f})")
print(f"t-statistic: {t_stat:.2f}, {fmt_p(p_t)}")
print(f"Conclusion: {'Significant' if p_t < 0.05 else 'Not significant'} difference")

# Test 3: Correlation -- median income vs. house value
r, p_r = stats.pearsonr(df_clean['median_income'], df_clean['median_house_value'])
rho, p_rho = stats.spearmanr(df_clean['median_income'], df_clean['median_house_value'])
print("\nTest 3: Correlation -- median income vs. house value")
print(f"Pearson r = {r:.3f} (r^2 = {r ** 2:.3f}), {fmt_p(p_r)}")
print(f"Spearman rho = {rho:.3f}, {fmt_p(p_rho)}")
print(f"Conclusion: {'Significant' if p_r < 0.05 else 'Not significant'} relationship")

# Test 4: Chi-square -- is being a high-value area (top 25%) related to location?
df_clean['high_value'] = (df_clean['median_house_value'] >=
                          df_clean['median_house_value'].quantile(0.75)).astype(int)
subset = df_clean[df_clean['ocean_proximity'] != 'ISLAND']
table = pd.crosstab(subset['ocean_proximity'].cat.remove_unused_categories(),
                    subset['high_value'])
chi2, p_chi, dof, _ = stats.chi2_contingency(table)
n = table.values.sum()
cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
print("\nTest 4: Chi-square -- high-value area (top 25%) vs. ocean proximity")
print(table)
print("Share of high-value areas in each group:")
print((table[1] / table.sum(axis=1)).round(3))
print(f"Chi-square = {chi2:.2f}, df = {dof}, {fmt_p(p_chi)}, Cramer's V = {cramers_v:.3f}")
print(f"Conclusion: {'Significant' if p_chi < 0.05 else 'Not significant'} association")

"""
RESULTS AND INTERPRETATION (from running the code above):

CLEANED DATASET:
- data/housing_clean.csv: 20,640 rows, 15 columns (10 original + 5 added)
- No remaining missing values, no duplicates

DESCRIPTIVE STATISTICS:
- Median house value: mean $206,856, median $179,700, range $14,999 - $500,001.
  The mean is above the median (skew 0.98), so a few expensive areas pull
  the average up. The median is the better "typical" value.
- Median household income: mean $38,707, median $35,348 (1990 dollars).
- Housing age: mean 28.6 years, almost symmetric (skew 0.06).
- Rooms per household: median 5.2. Population per household: median 2.8.
  Both have extreme maximums (141.9 rooms, 1,243 people per household),
  likely group housing such as dorms, prisons or resorts. We kept them, but
  should use medians or robust methods for these columns.
- By location: INLAND areas have a median value of $108,500, less than half of
  the coastal groups (<1H OCEAN $214,850, NEAR OCEAN $229,450, NEAR BAY
  $233,800).
- Strongest correlation with house value: median_income (r = 0.69).
  bedrooms_per_room is negatively related (r = -0.26): areas where a larger
  share of rooms are bedrooms (smaller homes) are cheaper.

INFERENTIAL ANALYSIS (alpha = 0.05):

Test 1 - One-way ANOVA (house value across 4 ocean proximity groups):
- F = 2144.42, p < 0.001, eta-squared = 0.238
- Conclusion: house values differ significantly between location groups.
  Location alone explains about 24% of the variation in house value.
- Because house values are skewed, we also ran Kruskal-Wallis
  (H = 6627.68, p < 0.001), which agrees.

Test 2 - Welch's t-test (coastal vs. inland):
- Coastal average: $244,959 (n = 14,084). Inland average: $124,805 (n = 6,551)
- Difference: $120,154 (95% CI: $117,639 to $122,668), t = 93.66, p < 0.001
- Conclusion: coastal block groups are worth about $120k more on average.
  Welch's version was used because the two groups have very different
  variances (std $112k vs. $70k).

Test 3 - Correlation (median income vs. house value):
- Pearson r = 0.688 (r^2 = 0.473), Spearman rho = 0.677, both p < 0.001
- Conclusion: a strong positive relationship. Income alone explains about
  47% of the variation in house value, making it the single best predictor
  for later modeling.

Test 4 - Chi-square (high-value area [top 25%] vs. ocean proximity):
- Share of high-value areas: NEAR BAY 41.6%, NEAR OCEAN 39.2%,
  <1H OCEAN 31.3%, INLAND 4.6%
- Chi-square = 2261.52, df = 3, p < 0.001, Cramer's V = 0.331
- Conclusion: location and being a high-value area are moderately strongly
  associated. An inland block group is very unlikely to be high-value.

CAVEATS:
- With 20,000+ rows, almost any difference is statistically significant, so
  we focused on effect sizes (eta-squared, r^2, Cramer's V, the dollar
  difference) to judge practical importance.
- The $500,001 cap means the true values of the most expensive areas are
  higher, so coastal averages and the income correlation are likely
  UNDERESTIMATED.
- These are correlations, not causes: coastal areas differ from inland areas
  in many ways (jobs, climate, density), not just ocean distance.
- Block groups are aggregates, so results describe neighborhoods, not
  individual homes or households.
"""
