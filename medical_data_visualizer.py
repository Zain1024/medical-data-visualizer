import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('medical_examination.csv')
df['x'] = (df['weight'] / ((df['height'] / 100) ** 2) > 25).astype(int)
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

def draw_cat_plot():
    d = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'x'])
    d = d.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    g = sns.catplot(data=d, x='variable', y='total', hue='value', col='cardio', kind='bar')
    f = g.fig
    return f

def draw_heat_map():
    a = df.copy()
    a = a[a['ap_lo'] <= a['ap_hi']]
    a = a[(a['height'] >= a['height'].quantile(0.025)) & (a['height'] <= a['height'].quantile(0.975))]
    a = a[(a['weight'] >= a['weight'].quantile(0.025)) & (a['weight'] <= a['weight'].quantile(0.975))]
    c = a.corr()
    m = np.triu(np.ones_like(c, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(c, mask=m, annot=True, fmt='.1f', center=0, vmax=0.3, vmin=-0.1, square=True, linewidths=0.5, cbar_kws={'shrink': 0.5}, ax=ax)
    return fig

if __name__ == '__main__':
    p1 = draw_cat_plot()
    p1.savefig('catplot.png')
    p2 = draw_heat_map()
    p2.savefig('heatmap.png')
