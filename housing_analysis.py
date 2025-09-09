import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load housing.csv
housing = pd.read_csv(r'D:/homeprediction/LilHomie-master/housing.csv')

# Step 2: Clean data - convert to numeric & drop invalid rows
housing_cleaned = housing.apply(pd.to_numeric, errors='coerce').dropna()

# Step 3: Define heatMap function (updated)
def heatMap(df, mirror=True):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(15, 6))
    colormap = sns.diverging_palette(220, 10, as_cmap=True)

    if mirror:
        sns.heatmap(corr, cmap=colormap, annot=True, fmt=".2f", ax=ax)
    else:
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap=colormap, annot=True, fmt=".2f", ax=ax)

    ax.set_xticks(np.arange(len(corr.columns)) + 0.5)
    ax.set_xticklabels(corr.columns, rotation=45, ha='right')
    ax.set_yticks(np.arange(len(corr.columns)) + 0.5)
    ax.set_yticklabels(corr.columns)
    plt.tight_layout()
    plt.show()

# Step 4: Plot heatmap with cleaned housing data
heatMap(housing_cleaned, mirror=False)
