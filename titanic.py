import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

Titanic = pd.read_csv(r"titanic.py")
Titanic.head()

Titanic.shape

Titanic.isnull().sum()

sns.heatmap(Titanic.isnull(), cmap="spring")

Titanic.head()

Titanic.drop("deck", axis=1, inplace=True)
Titanic.head()

Titanic.dropna(inplace=True)

sns.heatmap(Titanic.isnull(), cbar=False)
Titanic.isnull().sum()

pd.get_dummies(Titanic["sex"]).head()

sex = pd.get_dummies(Titanic["sex"], drop_first=True)

sex.head(4)
pd.get_dummies(Titanic["embarked"]).head(4)

arked = pd.get_dummies(Titanic["embarked"], drop_first=True)
pclass = pd.get_dummies(Titanic["pclass"], drop_first=True)

pclass.head(4)

Titanic = pd.concat([Titanic, sex, pclass], axis=1)
Titanic.head()