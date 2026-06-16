import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

dataset = [
    ['Milk', 'Bread', 'Butter'],
    ['Milk', 'Bread'],
    ['Milk', 'Diaper', 'Beer', 'Eggs'],
    ['Bread', 'Butter'],
    ['Milk', 'Bread', 'Diaper', 'Beer'],
    ['Bread', 'Diaper', 'Beer']
]

te = TransactionEncoder()
te_ary = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_ary, columns=te.columns_)

print("----- ONE-HOT ENCODED DATASET -----")
print(df.head())

frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

print("\n----- FREQUENT ITEMSETS -----")
print(frequent_itemsets)

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.7
)

print("\n----- ASSOCIATION RULES -----")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])