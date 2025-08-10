# Task: Analyzing Data with Pandas & Visualizing with Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# --------------------------
# Task 1: Load & Explore Data
# --------------------------

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display first rows
print("First 5 rows:")
print(df.head())

# Check structure and missing values
print("\nData Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------
# Task 2: Basic Data Analysis
# --------------------------

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Group by species and calculate mean
species_mean = df.groupby('species').mean()
print("\nAverage measurements per species:")
print(species_mean)

# Simple pattern observation
print("\nObservation:")
print("Setosa generally has smaller petal and sepal sizes than Virginica.")

# --------------------------
# Task 3: Data Visualization
# --------------------------

# 1. Line chart - Sepal length per index
plt.figure(figsize=(8, 5))
plt.plot(df['sepal length (cm)'], label='Sepal Length')
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - Average petal length per species
species_mean['petal length (cm)'].plot(kind='bar', color=['red', 'green', 'blue'])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - Petal width distribution
plt.hist(df['petal width (cm)'], bins=10, color='purple', edgecolor='black')
plt.title("Petal Width Distribution")
plt.xlabel("Petal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - Sepal length vs Petal length
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], c=df['species'].cat.codes, cmap='viridis')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label='Species Code')
plt.show()
