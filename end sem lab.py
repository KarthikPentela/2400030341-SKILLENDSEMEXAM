import pandas as pd
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
titanic = sns.load_dataset('titanic')

# Select relevant columns
cols = ['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
df = titanic[cols].copy()

# Handle missing values
df['age'].fillna(df['age'].median(), inplace=True)
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

# Scale the 'fare' feature
scaler = StandardScaler()
df['fare_scaled'] = scaler.fit_transform(df[['fare']])

# Convert categorical variables to dummy variables
df_encoded = pd.get_dummies(df, columns=['sex', 'embarked', 'pclass'], drop_first=True)

# Plot pairplot grouped by survival
sns.pairplot(df_encoded, hue='survived')
plt.show()

# Show first five rows
print(df_encoded.head())
