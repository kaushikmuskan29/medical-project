import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.tools.tools import add_constant
import statsmodels.api as sm
import scipy.stats as stats
import pickle
import json
import os

def main():
    print("--- 1. Loading and Exploring Data ---")
    data_path = 'insurance.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = pd.read_csv(data_path)
    df = df.dropna()

    print("\n--- 2. Data Preprocessing & EDA Plots ---")
    # Generate EDA plots
    sns.set_theme(style="whitegrid")
    
    # 1. Age vs Charges
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='age', y='charges', hue='smoker', alpha=0.7, palette="Set1")
    plt.title('Age vs Charges (colored by smoker)')
    plt.tight_layout()
    plt.savefig('age_vs_charges.png')
    
    # 2. Smoker vs Charges
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='smoker', y='charges', palette="Set2", hue='smoker', legend=False)
    plt.title('Charges Distribution by Smoker Status')
    plt.tight_layout()
    plt.savefig('smoker_vs_charges.png')

    df['sex'] = df['sex'].map({'female': 0, 'male': 1})
    df['smoker'] = df['smoker'].map({'no': 0, 'yes': 1})
    df = pd.get_dummies(df, columns=['region'], drop_first=True)
    
    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')

    # Log Transformation of Target
    y = np.log1p(df['charges'])
    X = df.drop('charges', axis=1).astype(float)

    print("\n--- 3. Statsmodels OLS & Advanced Diagnostics ---")
    X_sm = add_constant(X)
    ols_model = sm.OLS(y, X_sm).fit()
    
    # Save OLS summary as CSV
    summary_df = pd.DataFrame({
        "Coefficient": ols_model.params,
        "Std Error": ols_model.bse,
        "t-Statistic": ols_model.tvalues,
        "p-Value": ols_model.pvalues,
        "CI Lower (2.5%)": ols_model.conf_int()[0],
        "CI Upper (97.5%)": ols_model.conf_int()[1]
    })
    summary_df.to_csv('ols_summary.csv')
    
    # AIC, BIC
    aic = ols_model.aic
    bic = ols_model.bic
    
    # Cook's Distance
    influence = OLSInfluence(ols_model)
    cooks_d = influence.cooks_distance[0]
    n = len(X)
    influential_points = np.sum(cooks_d > (4 / n))
    
    diag_data = {
        "aic": aic,
        "bic": bic,
        "influential_points": int(influential_points),
        "total_observations": n
    }
    with open('advanced_diagnostics.json', 'w') as f:
        json.dump(diag_data, f)

    print("\n--- 4. Variance Inflation Factor (VIF) Analysis ---")
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_sm.columns
    vif_data["VIF"] = [variance_inflation_factor(X_sm.values, i) for i in range(len(X_sm.columns))]
    vif_data[vif_data['Feature'] != 'const'].to_csv('vif_data.csv', index=False)

    print("\n--- 5. Splitting Data into Training and Testing Sets ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\n--- 6. Cross-Validation & Hyperparameter Tuning ---")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # CV for Linear Regression (Pipeline)
    lr_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('lr', LinearRegression())
    ])
    
    lr_cv_r2, lr_cv_rmse = [], []
    rf_cv_r2, rf_cv_rmse = [], []
    
    for train_idx, val_idx in kf.split(X):
        X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
        y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
        
        # Linear Regression
        lr_pipeline.fit(X_train_cv, y_train_cv)
        lr_val_preds = np.expm1(lr_pipeline.predict(X_val_cv))
        y_val_orig = np.expm1(y_val_cv)
        
        lr_cv_r2.append(r2_score(y_val_orig, lr_val_preds))
        lr_cv_rmse.append(np.sqrt(mean_squared_error(y_val_orig, lr_val_preds)))
        
        # Random Forest (Base)
        rf_base = RandomForestRegressor(random_state=42)
        rf_base.fit(X_train_cv, y_train_cv)
        rf_val_preds = np.expm1(rf_base.predict(X_val_cv))
        
        rf_cv_r2.append(r2_score(y_val_orig, rf_val_preds))
        rf_cv_rmse.append(np.sqrt(mean_squared_error(y_val_orig, rf_val_preds)))
        
    cv_results = {
        "Linear Regression": {
            "Mean R2": np.mean(lr_cv_r2), "Std R2": np.std(lr_cv_r2),
            "Mean RMSE": np.mean(lr_cv_rmse), "Std RMSE": np.std(lr_cv_rmse)
        },
        "Random Forest": {
            "Mean R2": np.mean(rf_cv_r2), "Std R2": np.std(rf_cv_r2),
            "Mean RMSE": np.mean(rf_cv_rmse), "Std RMSE": np.std(rf_cv_rmse)
        }
    }
    
    with open('cv_results.json', 'w') as f:
        json.dump(cv_results, f)

    print("\n--- 7. Hyperparameter Tuning (Random Forest) ---")
    param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf_tuned = RandomForestRegressor(random_state=42)
    random_search = RandomizedSearchCV(
        estimator=rf_tuned, param_distributions=param_dist, 
        n_iter=10, cv=3, random_state=42, n_jobs=-1, scoring='neg_mean_squared_error'
    )
    random_search.fit(X_train, y_train)
    best_rf_model = random_search.best_estimator_

    tuning_results = {
        "best_params": random_search.best_params_
    }
    with open('tuning_results.json', 'w') as f:
        json.dump(tuning_results, f)

    print("\n--- 8. Training Final Models & Evaluating ---")
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    # Linear Regression with Poly Features
    lr_model = LinearRegression()
    lr_model.fit(X_train_poly, y_train)
    
    # Extract LR coefficients
    feature_names = poly.get_feature_names_out(X.columns)
    lr_coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": lr_model.coef_,
        "Abs_Magnitude": np.abs(lr_model.coef_)
    })
    top10_lr = lr_coef_df.sort_values(by="Abs_Magnitude", ascending=False).head(10).drop(columns=["Abs_Magnitude"])
    top10_lr.to_csv('lr_top10_coef.csv', index=False)

    lr_log_preds = lr_model.predict(X_test_poly)
    rf_log_preds = best_rf_model.predict(X_test)

    lr_preds = np.expm1(lr_log_preds)
    rf_preds = np.expm1(rf_log_preds)
    y_test_original = np.expm1(y_test)

    lr_rmse = np.sqrt(mean_squared_error(y_test_original, lr_preds))
    rf_rmse = np.sqrt(mean_squared_error(y_test_original, rf_preds))
    lr_r2 = r2_score(y_test_original, lr_preds)
    rf_r2 = r2_score(y_test_original, rf_preds)

    print("\n--- 9. Feature Importance (Tuned Random Forest) ---")
    feature_importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    feature_importances.to_csv('feature_importance.csv', index=False)

    print("\n--- 9. Visualizations (Residuals & Q-Q Plot) ---")
    sns.set_theme(style="darkgrid")
    
    residuals = y_test_original - rf_preds
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=rf_preds, y=residuals, alpha=0.6, color='#4facfe')
    plt.axhline(0, color='red', linestyle='--')
    plt.title('Residuals vs Predicted Values (Random Forest)')
    plt.xlabel('Predicted Charges ($)')
    plt.ylabel('Residuals (Actual - Predicted)')
    plt.tight_layout()
    plt.savefig('residual_plot.png')
    
    plt.figure(figsize=(8, 6))
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Q-Q Plot of Residuals')
    plt.tight_layout()
    plt.savefig('qq_plot.png')

    print("\n--- 10. Saving Tuned Random Forest Model ---")
    model_data = {
        'model': best_rf_model,
        'features': list(X.columns),
        'metrics': {'r2': rf_r2, 'rmse': rf_rmse}
    }
    with open('rf_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("Random Forest model, features, and metrics saved to 'rf_model.pkl'.")

if __name__ == "__main__":
    main()
