# Student submission for Milestone 3
# Authors: Arav Bhatt, Omer Ozgul
# Milestone 3 written by Omer Ozgul

import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots

df_clean = pd.read_csv('data/housing_clean.csv')

# income groups (same quintiles as the report)
quintiles = ['Q1 (lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (highest)']
df_clean['income_group'] = pd.qcut(df_clean['median_income'], 5, labels=quintiles)
df_clean['capped'] = df_clean['value_capped'].map({0: 'Not capped', 1: 'Capped at $500,001'})

# ISLAND only has 5 rows so we leave it out (same as Milestone 1 tests)
df = df_clean[df_clean['ocean_proximity'] != 'ISLAND']
locations = ['INLAND', '<1H OCEAN', 'NEAR OCEAN', 'NEAR BAY']

# 1. Map: one trace per location so the dropdown can filter it
map_figs = []
for loc in locations:
    map_figs.append(px.scatter_geo(df[df['ocean_proximity'] == loc], lat='latitude', lon='longitude',
                                   color='median_house_value',
                                   hover_data=['median_house_value', 'income_usd', 'housing_median_age',
                                               'ocean_proximity']))

# 2. Scatter: income vs. house value, capped rows in a different color
scatter = px.scatter(df, x='income_usd', y='median_house_value', color='capped',
                     hover_data=['ocean_proximity', 'housing_median_age'],
                     color_discrete_sequence=px.colors.qualitative.Safe)

# 3. Bar: median house value by location for each income group
groups = ['All incomes'] + quintiles
bar_figs = []
for g in groups:
    sub = df if g == 'All incomes' else df[df['income_group'] == g]
    med = sub.groupby('ocean_proximity')['median_house_value'].median().reindex(locations).reset_index()
    bar_figs.append(px.bar(med, x='ocean_proximity', y='median_house_value', text_auto='.3s',
                           color_discrete_sequence=px.colors.qualitative.Safe))

# Put the dashboard together
dashboard = make_subplots(rows=2, cols=2,
                          specs=[[{'type': 'geo', 'rowspan': 2}, {'type': 'xy'}],
                                 [None, {'type': 'xy'}]],
                          subplot_titles=('Map of house values', 'Income vs. house value',
                                          'Median house value by location (pick an income group)'),
                          vertical_spacing=0.15)

for fig in map_figs:
    for trace in fig.data:
        trace.marker.size = 3
        dashboard.add_trace(trace, row=1, col=1)
map_traces = list(range(0, len(dashboard.data)))

first = len(dashboard.data)
for trace in scatter.data:
    trace.marker.opacity = 0.4
    dashboard.add_trace(trace, row=1, col=2)
scatter_traces = list(range(first, len(dashboard.data)))

first = len(dashboard.data)
for i, fig in enumerate(bar_figs):
    for trace in fig.data:
        trace.visible = (i == 0)
        trace.showlegend = False
        dashboard.add_trace(trace, row=2, col=2)
bar_traces = list(range(first, len(dashboard.data)))

# Dropdown: filter the map by location
map_buttons = [{'label': 'All locations', 'method': 'restyle',
                'args': [{'visible': [True] * len(locations)}, map_traces]}]
for i, loc in enumerate(locations):
    visible = [False] * len(locations)
    visible[i] = True
    map_buttons.append({'label': loc, 'method': 'restyle', 'args': [{'visible': visible}, map_traces]})

# Buttons: show or hide the capped rows
capped_buttons = [
    {'label': 'Show capped values', 'method': 'restyle', 'args': [{'visible': [True, True]}, scatter_traces]},
    {'label': 'Hide capped values', 'method': 'restyle', 'args': [{'visible': [True, False]}, scatter_traces]},
]

# Slider: pick an income group for the bar chart
steps = []
for i, g in enumerate(groups):
    visible = [False] * len(groups)
    visible[i] = True
    steps.append({'label': g, 'method': 'restyle', 'args': [{'visible': visible}, bar_traces]})

dashboard.update_layout(
    title={'text': 'California Housing Dashboard (1990 Census)<br>'
                   f'<sup>{len(df):,} block groups | Median house value: ${df["median_house_value"].median():,.0f} | '
                   f'Median income: ${df["income_usd"].median():,.0f}</sup>', 'x': 0.5, 'y': 0.97},
    height=850, width=1350,
    coloraxis={'colorscale': 'Viridis', 'colorbar': {'title': 'House value ($)', 'x': -0.08}},
    legend={'x': 0.99, 'xanchor': 'right', 'y': 0.62},
    margin={'t': 170, 'b': 120},
    updatemenus=[
        {'buttons': map_buttons, 'direction': 'down', 'x': 0.0, 'xanchor': 'left', 'y': 1.12},
        {'buttons': capped_buttons, 'type': 'buttons', 'direction': 'right', 'x': 0.55, 'xanchor': 'left', 'y': 1.12},
    ],
    sliders=[{'active': 0, 'steps': steps, 'x': 0.55, 'len': 0.45, 'y': -0.05,
              'currentvalue': {'prefix': 'Income group: '}}],
)
dashboard.update_geos(scope='north america', fitbounds='locations', showocean=True, oceancolor='lightblue',
                      showsubunits=True)
dashboard.update_xaxes(title_text='Median income ($)', row=1, col=2)
dashboard.update_yaxes(title_text='House value ($)', row=1, col=2)
dashboard.update_xaxes(title_text='Ocean proximity', row=2, col=2)
dashboard.update_yaxes(title_text='Median house value ($)', range=[0, 450000], row=2, col=2)

dashboard.write_html('dashboard.html')
print("Interactive dashboard saved as 'dashboard.html'")

print("\nMedian house value by location within each income group:")
print(df.groupby(['income_group', 'ocean_proximity'], observed=True)['median_house_value']
      .median().unstack()[locations])

"""
INTERACTION FEATURES:
- Hover over the map or scatter plot to see house value, income, house age
  and location for a block group
- Dropdown filters the map to one ocean proximity group
- Buttons show or hide the 965 capped rows in the scatter plot
- Slider changes the bar chart to one income group (quintile)
- Zoom and pan with the Plotly toolbar

WHAT INTERACTION ADDS:
- The slider answers something the static charts could not: is location
  just a stand-in for income? No. Inside every income group, INLAND is
  still much cheaper than the coast (Q1: INLAND $71k vs. $125k-$140k
  coastal; Q5: $219k vs. $321k-$395k). So both income and location matter.
- The map dropdown shows where each group actually is (INLAND is the
  Central Valley and desert, NEAR BAY is only the Bay Area).
- Hiding the capped rows makes it easy to see the flat line at $500,001
  is the data cap, not real house values.
- Hover lets you check single neighborhoods without adding labels.

REVISION PLAN:
- We can rename the hover text since now it only shows raw column names.
- We can add a instructions section for ease of use. 
- We can add a income filter to the map so that user cna see where high and low income neighborhoods are.
"""
