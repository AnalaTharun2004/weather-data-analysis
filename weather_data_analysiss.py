import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def main():
    # 1. Load the dataset
    df = pd.read_csv(r'c:\Users\anala\Downloads\basic\basic\weather.csv')

    # 2. Data Exploration
    print("Dataset Info:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nSummary Statistics:")
    print(df.describe())

    # 3. Data Visualization: Pair Plot
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    if len(numeric_cols) > 1:
        sns.pairplot(df[numeric_cols].dropna())
        plt.gcf().suptitle('Pair Plot of Numeric Weather Features', y=1.02)
        plt.show()
    else:
        print("Not enough numeric columns for pairplot.")

    # 4. Feature Engineering (Example: Add 'TempRange' column)
    if 'MaxTemp' in df.columns and 'MinTemp' in df.columns:
        df['TempRange'] = df['MaxTemp'] - df['MinTemp']

    # 5. Data Analysis: Correlation Matrix
    print("\nCorrelation Matrix:")
    print(df.corr(numeric_only=True))

    # 6. Data Visualization (Part 2): Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.show()

    # 7. Advanced Analysis: Rainfall Prediction using Linear Regression
    if all(col in df.columns for col in ['Rainfall', 'MaxTemp', 'MinTemp']):
        features = ['MaxTemp', 'MinTemp']
        # Drop rows with missing values in features or target
        df_lr = df.dropna(subset=features + ['Rainfall'])
        X = df_lr[features]
        y = df_lr['Rainfall']
        if not X.empty and not y.empty:
            model = LinearRegression()
            model.fit(X, y)
            print("\nLinear Regression Coefficients for Rainfall Prediction:")
            for feat, coef in zip(features, model.coef_):
                print(f"{feat}: {coef:.4f}")
            print(f"Intercept: {model.intercept_:.4f}")
        else:
            print("Not enough data for linear regression.")
    else:
        print("Required columns for regression not found.")

    # 8. Conclusions and Insights
    print("\nConclusions and Insights:")
    print("- Data exploration and visualization provide an overview of the weather dataset.")
    print("- Feature engineering (e.g., TempRange) can help in further analysis.")
    print("- Correlation analysis reveals relationships between variables.")
    print("- Linear regression gives a basic prediction model for rainfall based on temperature features.")

    # 9. Save or Display Results (Optional: Save correlation matrix to CSV)
    df.corr(numeric_only=True).to_csv('weather_correlation_matrix.csv')

if __name__ == "__main__":
    main()