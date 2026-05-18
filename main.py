import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_data(filepath):
    """Load the CSV and show basic stats."""
    print("\n--- Step 1: Load Data ---")
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} patients, {df.shape[1]} features.")
    
    # Show how many are sick vs healthy
    print("\nTarget breakdown (1=Sick, 0=Healthy):")
    print(df['target'].value_counts().to_string())
    return df

def clean_data(df, base_dir):
    """Fill missing values, fix outliers, and plot correlations."""
    print("\n--- Step 2: Clean Data ---")
    
    # 1. Fix missing data
    if df.isnull().sum().sum() > 0:
        print("Found missing values. Filling with median...")
        df.fillna(df.median(), inplace=True)
    else:
        print("Dataset is clean. No missing values!")

    # 2. Fix outliers using IQR
    continuous = ['trestbps', 'chol', 'thalach', 'oldpeak']
    print(f"Capping outliers for: {continuous}")
    
    for col in continuous:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        # Clip values that are too high or too low
        df[col] = np.clip(df[col], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # 3. Save correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlations")
    plt.tight_layout()
    
    path = os.path.join(base_dir, 'correlation_heatmap.png')
    plt.savefig(path)
    plt.close()
    print(f"Saved heatmap to {path}")
    
    return df

def check_demographics(df, base_dir):
    """Answer clinical questions about age and gender."""
    print("\n--- Step 3: Demographics ---")
    
    # Age risk (< 45)
    young = df[df['age'] < 45]
    if len(young) > 0:
        risk = (len(young[young['target'] == 1]) / len(young)) * 100
        print(f"Patients under 45 disease rate: {risk:.1f}%")
    
    # Gender risk (1=Male, 0=Female)
    risk_by_gender = df.groupby('sex')['target'].mean() * 100
    print(f"Female disease rate: {risk_by_gender.get(0, 0):.1f}%")
    print(f"Male disease rate: {risk_by_gender.get(1, 0):.1f}%")
    
    # Save demographic plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    plot_df = df.copy()
    plot_df['Age Group'] = np.where(df['age'] < 45, '< 45', '>= 45')
    
    sns.countplot(x='Age Group', hue='target', data=plot_df, ax=axes[0])
    axes[0].set_title('Disease by Age')
    
    sns.countplot(x='sex', hue='target', data=plot_df, ax=axes[1])
    axes[1].set_title('Disease by Gender')
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(['Female', 'Male'])
    
    path = os.path.join(base_dir, 'demographics.png')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved plots to {path}")

def train_models(df, base_dir):
    """Train ML models and rank the most important features."""
    print("\n--- Step 4: ML Models ---")
    
    # Split features and target
    X, y = df.drop('target', axis=1), df['target']
    
    # Scale numbers so distance-based models (like KNN) work properly
    X_scaled = StandardScaler().fit_transform(X)
    
    # Split into 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )
    
    models = {
        'LogReg': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    
    # Train and test each model
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, preds),
            'Recall': recall_score(y_test, preds),
            'F1': f1_score(y_test, preds)
        })
        
    # Show final scoreboard
    print("\nModel Scoreboard:")
    scoreboard = pd.DataFrame(results).sort_values(by='Accuracy', ascending=False)
    print(scoreboard.to_string(index=False))
    
    # Find most important features using Random Forest
    rf = models['Random Forest']
    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    
    print("\nTop 3 Important Features:")
    print(importance.head(3).to_string())
    
    # Save importance plot
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importance.values, y=importance.index, hue=importance.index, legend=False, palette='viridis')
    plt.title('Feature Importance')
    plt.tight_layout()
    
    path = os.path.join(base_dir, 'feature_importance.png')
    plt.savefig(path)
    plt.close()
    print(f"Saved feature plot to {path}")

def main():
    print("=" * 40)
    print("Heart Disease Data Mining")
    print("=" * 40)
    
    base_dir = '/Users/ahmednafea/Desktop/heart_dm'
    path = os.path.join(base_dir, 'heart.csv')
    
    # Run the pipeline
    df = load_data(path)
    df = clean_data(df, base_dir)
    check_demographics(df, base_dir)
    train_models(df, base_dir)
    
    print("\nPipeline Complete!")

if __name__ == '__main__':
    main()
