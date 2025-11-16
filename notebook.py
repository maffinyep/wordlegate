# %%
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

# %%
df = pd.read_csv("datasets/players.csv").T


df.columns = df.iloc[0]
df = df.drop(df.index[0])
df

# %%
X, y = [], []
alphabet = [int.to_bytes(i).decode() for i in range(65, 65 + 26)]

for j, row in df.iterrows():
    X.append(row.to_list())
    one_hot = [1 if e in j else 0 for e in alphabet]
    y.append(one_hot)

# %%
outcomes = {
    "Alice": 3,
    "Bob": 4,
    "Trudy": 4,
    "Dave": 4,
    "Eve": 4,
    "Sam": 4,
    "Mallory": 4,
}
today_scores = list(outcomes.values())

# %%
model = LinearRegression()
res = model.fit(X, y).predict([today_scores])

LINREG = dict(zip(alphabet, res[0]))
sorted(tuple(LINREG.items()), key=lambda x: x[1], reverse=True)

# %%
ares = []
for j, e in enumerate(alphabet):
    try:
        model = LogisticRegression()
        y_j = [obs[j] for obs in y]
        res = model.fit(X, y_j).predict_proba([today_scores])
        ares.append((e, res[0][1]))
    except ValueError:
        print(f"cannot fit letter {e}")

LOGREG = dict(sorted(ares, key=lambda x: x[1], reverse=True))
sorted(tuple(LOGREG.items()), key=lambda x: x[1], reverse=True)

# %%
with open("datasets/all.txt") as f:
    lines = f.readlines()
words = [l.split()[5] for l in lines]

# %%
with open("datasets/past.txt") as f:
    lines = f.readlines()
right = [l.split()[3] for l in lines]

# %%
left = [w for w in words if w not in right]
PRIOR = {e: sum(e in w for w in left) / len(left) for e in alphabet}
# sorted(tuple(PRIOR.items()), key=lambda x: x[1], reverse=True)

# %%
LIN_PRI = {
    e: (LINREG[e] - PRIOR[e]) / PRIOR[e] for e in alphabet if e in LINREG and e in PRIOR
}
sorted(tuple(LIN_PRI.items()), key=lambda x: x[1], reverse=True)
# %%
LOG_PRI = {
    e: (LOGREG[e] - PRIOR[e]) / PRIOR[e] for e in alphabet if e in LOGREG and e in PRIOR
}
sorted(tuple(LOG_PRI.items()), key=lambda x: x[1], reverse=True)
# %%

# %%
today_word = "DEBUT"
one_hot = [1 if e in today_word else 0 for e in alphabet]

model = LinearRegression()
p = model.fit(y, X).predict([one_hot])
