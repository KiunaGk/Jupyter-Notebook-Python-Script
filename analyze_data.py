# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== Data Analysis with Pandas and Matplotlib ===\n")

# Task 1: Load and Explore the Dataset
try:
    # Load the Iris dataset
    print("1. LOADING AND EXPLORING THE DATASET")
    print("-" * 40)
    
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore dataset structure
    print("\nDataset info:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())
    
    # Data cleaning (though Iris dataset is clean, we'll demonstrate the process)
    print("\nData cleaning:")
    if df.isnull().sum().sum() > 0:
        df_cleaned = df.dropna()
        print(f"Removed {len(df) - len(df_cleaned)} rows with missing values")
    else:
        df_cleaned = df.copy()
        print("No missing values found - no cleaning needed")
    
except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\n\n2. BASIC DATA ANALYSIS")
print("-" * 40)

# Basic statistics
print("Basic statistics for numerical columns:")
print(df_cleaned.describe())

# Group by species and compute means
print("\nMean values by species:")
species_means = df_cleaned.groupby('species').mean()
print(species_means)

# Additional analysis
print("\nInteresting findings:")
print(f"- Number of samples per species: {df_cleaned['species'].value_counts().to_dict()}")
print(f"- Range of sepal length: {df_cleaned['sepal length (cm)'].max() - df_cleaned['sepal length (cm)'].min():.2f} cm")
print(f"- Most consistent feature: {df_cleaned.std().idxmin()} (std: {df_cleaned.std().min():.4f})")

# Task 3: Data Visualization
print("\n\n3. DATA VISUALIZATION")
print("-" * 40)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Comprehensive Visualization', fontsize=16, fontweight='bold')

# 1. Line chart - Using index as pseudo-time series
axes[0, 0].plot(df_cleaned.index, df_cleaned['sepal length (cm)'], 
                label='Sepal Length', color='blue', alpha=0.7)
axes[0, 0].plot(df_cleaned.index, df_cleaned['petal length (cm)'], 
                label='Petal Length', color='red', alpha=0.7)
axes[0, 0].set_title('Trend of Sepal and Petal Length (by sample index)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart - Mean sepal length by species
species_means = df_cleaned.groupby('species')['sepal length (cm)'].mean()
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = axes[0, 1].bar(species_means.index, species_means.values, color=colors, alpha=0.8)
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Mean Sepal Length (cm)')

# Add value labels on bars
for bar, value in zip(bars, species_means.values):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f'{value:.2f}', ha='center', va='bottom')

# 3. Histogram - Distribution of sepal length
axes[1, 0].hist(df_cleaned['sepal length (cm)'], bins=15, color='skyblue', 
                edgecolor='black', alpha=0.7)
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# Add vertical lines for mean and median
mean_val = df_cleaned['sepal length (cm)'].mean()
median_val = df_cleaned['sepal length (cm)'].median()
axes[1, 0].axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
axes[1, 0].axvline(median_val, color='green', linestyle='--', label=f'Median: {median_val:.2f}')
axes[1, 0].legend()

# 4. Scatter plot - Sepal length vs Petal length
species_colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df_cleaned['species'].unique():
    species_data = df_cleaned[df_cleaned['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'],
                      label=species, alpha=0.7, s=60)

axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Adjust layout and display
plt.tight_layout()
plt.show()

# Additional advanced visualizations
print("\n4. ADDITIONAL ANALYSIS AND INSIGHTS")
print("-" * 40)

# Correlation heatmap (bonus)
plt.figure(figsize=(10, 8))
numeric_df = df_cleaned.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

# Create heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Correlation Matrix of Iris Dataset Features')
plt.tight_layout()
plt.show()

# Box plot by species
plt.figure(figsize=(12, 6))
df_melted = pd.melt(df_cleaned, id_vars=['species'], 
                   value_vars=['sepal length (cm)', 'sepal width (cm)', 
                              'petal length (cm)', 'petal width (cm)'])
sns.boxplot(x='variable', y='value', hue='species', data=df_melted)
plt.title('Distribution of Features by Species')
plt.xlabel('Features')
plt.ylabel('Measurements (cm)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Summary of findings
print("\nKEY FINDINGS:")
print("• Setosa species has the smallest petals but relatively wide sepals")
print("• Virginica has the largest sepals and petals on average")
print("• Petal length and width show strong positive correlation")
print("• Each species forms distinct clusters in the feature space")
print("• The dataset is well-balanced with 50 samples per species")

print("\n=== Analysis Complete ===")