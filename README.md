# 🏥 Premium Medical Insurance Predictor

## 📖 Problem Statement
The cost of medical insurance varies significantly based on an individual's personal and health factors, such as age, BMI, and smoking habits. For insurance companies, accurately predicting medical costs is crucial for setting fair, risk-adjusted premiums. For individuals, understanding how lifestyle choices impact these costs can empower better health and financial decisions. 

## 🎯 Objectives
- Build an accurate machine learning model to predict medical insurance costs.
- Perform rigorous statistical analysis to ensure the integrity of the predictive model.
- Provide a premium, user-friendly web interface that makes predictions accessible to everyone.
- Break down complex predictions into understandable insights for non-technical users.

## 📊 Dataset Information
The dataset used contains personal medical records and associated insurance charges. Key features include:
- **Age**: Age of primary beneficiary
- **Sex**: Insurance contractor gender (female, male)
- **BMI**: Body mass index (providing an understanding of body, weights that are relatively high or low relative to height)
- **Children**: Number of children covered by health insurance / Number of dependents
- **Smoker**: Smoking status
- **Region**: The beneficiary's residential area in the US (northeast, southeast, southwest, northwest)
- **Charges**: Individual medical costs billed by health insurance (Target Variable)

## 🛠️ Technologies Used
- **Language**: Python 3.x
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Statistical Analysis**: Statsmodels, SciPy
- **Data Visualization**: Matplotlib, Seaborn
- **Web Application**: Streamlit

## 🤖 Machine Learning Models Used
1. **Linear Regression (with Polynomial Features)**
2. **Random Forest Regressor** (Tuned via RandomizedSearchCV)

## ✨ Features of the Project
- **Interactive Web App**: A stunning UI built with Streamlit featuring glassmorphism and modern aesthetics.
- **Real-Time Predictions**: Instant dynamic cost prediction based on user inputs.
- **Academic Rigor**: Includes deep-dive tabs for Exploratory Data Analysis (EDA) and Advanced Statistical Modeling.
- **Beginner Friendly**: Clear, jargon-free explanations of how the AI works and why certain factors increase costs.

## ⚙️ Steps Performed
1. **Data Preprocessing**: Handling missing values, cleaning data, and standardizing inputs.
2. **Encoding**: One-hot encoding categorical variables (e.g., region) and label encoding binary features (e.g., sex, smoker).
3. **Log Transformation**: Applying `np.log1p` to the highly skewed `charges` variable to normalize the target distribution and satisfy linear regression assumptions.
4. **Polynomial Features**: Generating squared and interaction terms (degree=2) to help the baseline Linear Regression model capture basic non-linearities.
5. **VIF Analysis**: Calculating Variance Inflation Factors to detect and monitor multicollinearity among predictors.
6. **Residual Analysis**: Examining Q-Q plots and residual scatter plots to validate model fit and detect heteroscedasticity.
7. **Model Training**: Utilizing 5-Fold Cross-Validation (`Pipeline` for Linear Regression to prevent data leakage) to robustly evaluate models across multiple data splits.
8. **Hyperparameter Tuning**: Using `RandomizedSearchCV` to optimize the Random Forest Regressor (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`), ensuring maximum accuracy while preventing overfitting.

## 📈 Model Comparison Summary
Cross-validation provides more reliable evaluation by testing the model across multiple data splits instead of relying on one train-test split. The models were evaluated on both Mean R² and Mean Root Mean Squared Error (RMSE):

- **Linear Regression (Poly)**: R² ≈ 0.85 | RMSE ≈ $4,749
- **Tuned Random Forest**: R² ≈ 0.88 | RMSE ≈ $4,359

### Why Random Forest Performed Better
Linear Regression (even with polynomial features) struggles to capture complex, multi-dimensional interactions. For example, a high BMI combined with smoking drastically multiplies costs in a way that is difficult for linear formulas to map perfectly. The **Random Forest Regressor** natively builds decision trees that easily capture these deep conditional relationships, making it significantly more accurate for this specific dataset.

## 👶 Beginner's Guide: Understanding the AI

### What does "Insurance Prediction" mean?
Imagine you are buying car insurance. If you have a history of accidents, the insurance company charges more because they take on more risk. Medical insurance works similarly. This AI looks at a person's details (age, weight, smoking habits) and tries to predict their yearly medical bills to help set a fair insurance price.

### How do different factors affect your costs?
- 🚬 **Smoking (The Biggest Factor)**: Linked to severe long-term health issues. The AI predicts a massively higher cost for smokers.
- ⚖️ **BMI (Weight Factor)**: High BMI can lead to health problems. The AI found that having a high BMI is *especially* expensive if the person is also a smoker.
- 👤 **Age**: As we age, our bodies require more maintenance. Insurance costs slowly but steadily increase as you get older.

## 🚀 How to Run the Project

1. **Clone the repository** (if applicable) or download the project files.
2. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Train the models** (This generates the `rf_model.pkl` and visualization files):
   ```bash
   python train_model.py
   ```
4. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

## 📸 Screenshots
*(Add screenshots of your project here)*

- **Prediction Dashboard:** `[Insert Screenshot Here]`
- **EDA & Visualizations:** `[Insert Screenshot Here]`
- **Academic Analysis:** `[Insert Screenshot Here]`

## 🔮 Future Improvements
- Implement a deep learning model (e.g., simple neural network) to see if it outperforms Random Forest.
- Deploy the web application using a cloud provider (e.g., AWS, Heroku, or Streamlit Community Cloud).
- Add functionality to upload a CSV of multiple users and predict costs in bulk.

## 🏁 Conclusion
This project successfully demonstrates the end-to-end machine learning pipeline, from deep statistical analysis to building an interactive, premium frontend. By leveraging hyperparameter-tuned ensemble methods, we achieved a highly accurate predictive model that is both academically sound and practically useful for real-world insurance estimations.
