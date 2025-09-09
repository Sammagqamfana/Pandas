# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['species'] = [iris.target_names[i] for i in iris.target]

# Data exploration
print("Dataset Shape:", iris_df.shape)
print("\nFirst 5 rows:")
print(iris_df.head())
print("\nDataset Information:")
iris_df.info()
print("\nSummary Statistics:")
print(iris_df.describe())
print("\nSpecies Count:")
print(iris_df['species'].value_counts())

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Box plot of features by species
iris_df.boxplot(by='species', ax=axes[0,0])
axes[0,0].set_title('Feature Distribution by Species')
axes[0,0].tick_params(axis='x', rotation=45)

# Scatter plot of sepal length vs width
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, group in iris_df.groupby('species'):
    axes[0,1].scatter(group['sepal length (cm)'], group['sepal width (cm)'], 
                     label=species, alpha=0.7, c=colors[species])
axes[0,1].set_xlabel('Sepal Length (cm)')
axes[0,1].set_ylabel('Sepal Width (cm)')
axes[0,1].set_title('Sepal Length vs Width')
axes[0,1].legend()

# Scatter plot of petal length vs width
for species, group in iris_df.groupby('species'):
    axes[1,0].scatter(group['petal length (cm)'], group['petal width (cm)'], 
                     label=species, alpha=0.7, c=colors[species])
axes[1,0].set_xlabel('Petal Length (cm)')
axes[1,0].set_ylabel('Petal Width (cm)')
axes[1,0].set_title('Petal Length vs Width')
axes[1,0].legend()

# Histogram of sepal length distribution
for species in iris_df['species'].unique():
    species_data = iris_df[iris_df['species'] == species]['sepal length (cm)']
    axes[1,1].hist(species_data, alpha=0.7, label=species)
axes[1,1].set_xlabel('Sepal Length (cm)')
axes[1,1].set_ylabel('Frequency')
axes[1,1].set_title('Distribution of Sepal Length by Species')
axes[1,1].legend()

plt.tight_layout()
plt.show()

# Additional analysis: Correlation heatmap
numeric_df = iris_df.select_dtypes(include=['float64'])
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Iris Features')
plt.show()

# Findings and observations
print("\nKey Findings:")
print("1. Setosa species has distinctly smaller petals compared to the other two species.")
print("2. Virginica has the largest sepals and petals on average.")
print("3. There is a strong positive correlation between petal length and petal width (0.96).")
print("4. Sepal width has the weakest correlations with other features.")
print("5. Versicolor and virginica have some overlap in measurements, making them harder to distinguish than setosa.")