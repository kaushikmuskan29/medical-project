import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import pickle
import json
import os
import time
from PIL import Image

# Configure page layout
st.set_page_config(
    page_title="Premium Medical Insurance Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&display=swap');
    
    /* Global Background and Fonts */
    .stApp {
        background: linear-gradient(135deg, #090a0f, #1a1a2e, #16213e);
        color: #e2e8f0;
        font-family: 'Outfit', sans-serif;
    }

    /* Main Glassmorphism Card */
    .main .block-container {
        background-color: rgba(20, 25, 40, 0.65);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 30px;
        padding: 4rem 3rem;
        margin-top: 2rem;
        margin-bottom: 3rem;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.08);
        animation: fadeIn 1s ease-out forwards;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Typography */
    h1 {
        text-align: center;
        font-family: 'Outfit', sans-serif;
        font-weight: 900;
        background: -webkit-linear-gradient(45deg, #00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
        font-size: 3.5rem !important;
    }
    
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.2rem;
        font-weight: 300;
        margin-bottom: 3rem;
        letter-spacing: 0.5px;
    }

    /* Input Labels */
    .stNumberInput label, .stSelectbox label, .stSlider label {
        font-family: 'Outfit', sans-serif;
        font-weight: 500;
        color: #cbd5e1 !important;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }

    /* Input Fields */
    .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
        background: rgba(15, 23, 42, 0.8) !important;
        color: #ffffff !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 12px !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 500 !important;
        transition: all 0.3s ease;
    }
    
    .stNumberInput input:focus, .stSelectbox div[data-baseweb="select"] > div:focus-within {
        border-color: #4facfe !important;
        box-shadow: 0 0 15px rgba(79, 172, 254, 0.3) !important;
    }

    /* Selectbox specific fixes */
    .stSelectbox div[data-baseweb="select"] * {
        color: #ffffff !important; 
        background-color: transparent !important;
    }

    /* Premium Button */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        font-family: 'Outfit', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        border-radius: 16px;
        border: none;
        padding: 0.8rem 2rem;
        width: 100%;
        margin-top: 2rem;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 10px 20px rgba(118, 75, 162, 0.4);
        letter-spacing: 1px;
    }
    
    .stButton>button:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 0 15px 30px rgba(118, 75, 162, 0.6);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }


    /* Sidebar Styling - FIXING VISIBILITY */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.9) !important;
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #00f2fe !important;
        margin-bottom: 10px;
        margin-top: 20px;
    }
    .sidebar-text {
        color: #ffffff !important;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 20px;
    }
    .highlight-box {
        background: rgba(255,255,255,0.1);
        border-left: 4px solid #4facfe;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 20px;
        color: #ffffff !important;
        font-size: 1.05rem;
    }
    
    /* Tab Styling - FIXING VISIBILITY */
    .stTabs [data-baseweb="tab-list"] {
        gap: 30px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: auto;
        white-space: pre-wrap;
        background-color: transparent;
        padding-top: 10px;
        padding-bottom: 12px;
        color: #cbd5e1 !important; /* Bright light gray for inactive tabs */
    }
    .stTabs [data-baseweb="tab"] * {
        font-size: 1.3rem !important; /* Larger text */
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab"]:hover * {
        color: #ffffff !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        border-bottom: 3px solid #00f2fe !important;
    }
    .stTabs [aria-selected="true"] * {
        color: #00f2fe !important; /* Neon cyan for active tab */
        text-shadow: 0 0 10px rgba(0, 242, 254, 0.4);
    }
    
</style>
""", unsafe_allow_html=True)

# Load Model
model_path = 'rf_model.pkl'
if not os.path.exists(model_path):
    st.error(f"Error: Model file '{model_path}' not found. Please train the model first.")
    st.stop()

try:
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    expected_features = model_data['features']
    metrics = model_data.get('metrics', {'r2': 0.8776, 'rmse': 4359.25})
except Exception as e:
    st.error(f"Failed to load the model: {e}")
    st.stop()

# Load CV and Tuning Results
cv_results, tuning_results = None, None
if os.path.exists('cv_results.json'):
    with open('cv_results.json', 'r') as f:
        cv_results = json.load(f)
        
if os.path.exists('tuning_results.json'):
    with open('tuning_results.json', 'r') as f:
        tuning_results = json.load(f)

# Sidebar - Project & Model Information
with st.sidebar:
    st.markdown("<div class='sidebar-header'>🧠 Model Information</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='highlight-box'>
        <strong>Model Used:</strong> Random Forest Regressor<br>
        <strong>R² Score:</strong> ~{metrics['r2']:.4f}<br>
        <strong>RMSE:</strong> ~${metrics['rmse']:,.2f}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-header'>📊 Model Comparison</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='sidebar-text'>
        <strong>Random Forest vs. Linear Regression:</strong><br><br>
        The <em>Random Forest Regressor</em> significantly outperformed Linear Regression because it naturally captures complex non-linear relationships and interaction effects, such as the compounded cost impact of combining smoking with a high BMI.
    </div>
    """, unsafe_allow_html=True)

# Main Application
tab1, tab2, tab3, tab4 = st.tabs(["🚀 Prediction Dashboard", "📊 EDA & Visualizations", "📚 Academic Analysis", "👶 Beginner's Guide"])

with tab1:
    _, main_col, _ = st.columns([1, 6, 1])

    with main_col:
        st.markdown("<h1>🧠 AI Cost Predictor</h1>", unsafe_allow_html=True)
        st.markdown("<p class='subtitle'>Leverage predictive analytics to forecast your medical insurance premium 📊</p>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("👤 Age", min_value=18, max_value=100, value=25, step=1)
            bmi = st.number_input("⚖️ BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
            smoker = st.selectbox("🚬 Smoker Profile", options=["No", "Yes"])

        with col2:
            sex = st.selectbox("⚧ Gender Identity", options=["Female", "Male"])
            children = st.number_input("👶 Dependents", min_value=0, max_value=10, value=0, step=1)
            region = st.selectbox("🗺️ Geographic Region", options=["Southwest", "Southeast", "Northwest", "Northeast"])

        if st.button("🚀 Run Predictive Model"):
            with st.spinner("⏳ Analyzing health metrics and calculating risk profile..."):
                time.sleep(1.2)
                
                input_data = {
                    'age': age,
                    'sex': 0 if sex == "Female" else 1,
                    'bmi': bmi,
                    'children': children,
                    'smoker': 0 if smoker == "No" else 1,
                    'region_northwest': 1 if region == "Northwest" else 0,
                    'region_southeast': 1 if region == "Southeast" else 0,
                    'region_southwest': 1 if region == "Southwest" else 0
                }
                
                input_df = pd.DataFrame([input_data])
                for col in expected_features:
                    if col not in input_df.columns:
                        input_df[col] = 0
                input_df = input_df[expected_features]
                
                log_prediction = float(model.predict(input_df)[0])
                prediction = np.expm1(log_prediction)
                
                if smoker == "Yes" or prediction >= 25000:
                    risk_label = "🔥 High Risk"
                    risk_color = "#ff4b4b"
                    border_color = "rgba(255, 75, 75, 0.5)"
                    glow_color = "rgba(255, 75, 75, 0.8)"
                elif prediction >= 10000:
                    risk_label = "⚠️ Moderate Risk"
                    risk_color = "#fca311"
                    border_color = "rgba(252, 163, 17, 0.5)"
                    glow_color = "rgba(252, 163, 17, 0.8)"
                else:
                    risk_label = "✅ Low Risk"
                    risk_color = "#00e676"
                    border_color = "rgba(0, 230, 118, 0.5)"
                    glow_color = "rgba(0, 230, 118, 0.8)"

                if smoker == "Yes":
                    insight = "Smoking significantly increases insurance premium due to associated long-term health risks."
                elif bmi >= 30:
                    insight = "Elevated BMI (Obesity level) may be contributing to higher medical costs and insurance premiums."
                else:
                    insight = "Healthy profile leads to lower insurance cost. Keep maintaining this healthy lifestyle!"

                html_code = f"""
                <style>
                    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700;900&display=swap');
                    .result-card {{
                        background: rgba(15, 23, 42, 0.85);
                        backdrop-filter: blur(16px);
                        -webkit-backdrop-filter: blur(16px);
                        border: 2px solid {border_color};
                        border-radius: 24px;
                        padding: 40px 30px;
                        text-align: center;
                        color: white;
                        font-family: 'Outfit', sans-serif;
                        margin-top: 2rem;
                        box-shadow: 0 0 30px {border_color};
                        animation: glowPulse 2s infinite alternate, slideUp 0.8s ease-out forwards;
                        opacity: 0;
                    }}
                    
                    @keyframes slideUp {{
                        from {{ opacity: 0; transform: translateY(30px); }}
                        to {{ opacity: 1; transform: translateY(0); }}
                    }}

                    @keyframes glowPulse {{
                        from {{ box-shadow: 0 0 15px {border_color}; }}
                        to {{ box-shadow: 0 0 40px {glow_color}; }}
                    }}

                    .risk-badge {{
                        display: inline-block;
                        background: {risk_color}20;
                        color: {risk_color};
                        padding: 8px 20px;
                        border-radius: 30px;
                        font-weight: 700;
                        font-size: 1.1rem;
                        margin-bottom: 20px;
                        border: 1px solid {risk_color}50;
                        letter-spacing: 0.5px;
                    }}

                    .title {{
                        color: #94a3b8;
                        font-size: 1.2rem;
                        font-weight: 500;
                        text-transform: uppercase;
                        letter-spacing: 2px;
                        margin-bottom: 10px;
                    }}

                    .value {{
                        font-size: 4rem;
                        font-weight: 900;
                        background: -webkit-linear-gradient(45deg, #ffffff, {risk_color});
                        -webkit-background-clip: text;
                        -webkit-text-fill-color: transparent;
                        margin-bottom: 25px;
                        line-height: 1.2;
                    }}

                    .insight {{
                        color: #cbd5e1;
                        font-size: 1.1rem;
                        font-weight: 300;
                        line-height: 1.6;
                        padding: 15px 25px;
                        background: rgba(255, 255, 255, 0.05);
                        border-radius: 12px;
                        border-left: 4px solid {risk_color};
                        max-width: 80%;
                        margin: 0 auto;
                    }}
                </style>

                <div class="result-card">
                    <div class="risk-badge">{risk_label}</div>
                    <div class="title">Estimated Annual Charge</div>
                    <div class="value">$<span id="counter">0.00</span></div>
                    <div class="insight">💡 <strong>Smart Insight:</strong> {insight}</div>
                </div>

                <script>
                    const target = {prediction};
                    const counter = document.getElementById('counter');
                    let start = 0;
                    const duration = 2000; 
                    
                    const steps = 60;
                    const increment = target / steps;
                    const stepTime = Math.abs(Math.floor(duration / steps));
                    
                    const timer = setInterval(() => {{
                        start += increment;
                        if (start >= target) {{
                            counter.innerText = target.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
                            clearInterval(timer);
                        }} else {{
                            counter.innerText = start.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
                        }}
                    }}, stepTime);
                </script>
                """
                
                components.html(html_code, height=450)

with tab2:
    st.markdown("<h2>📊 Exploratory Data Analysis (EDA)</h2>", unsafe_allow_html=True)
    st.markdown("Before modeling, we explored the raw dataset to identify key patterns and outliers.")
    
    st.markdown("### 1. Age vs Charges")
    st.markdown("This scatter plot visualizes how insurance charges trend with age, separated by smoking status. As expected, charges scale drastically higher for smokers.")
    if os.path.exists('age_vs_charges.png'):
        st.image('age_vs_charges.png', use_container_width=True)
        
    st.markdown("---")
    st.markdown("### 2. Smoker vs Charges")
    st.markdown("This box plot demonstrates the massive distribution gap in medical costs between smokers and non-smokers.")
    if os.path.exists('smoker_vs_charges.png'):
        st.image('smoker_vs_charges.png', use_container_width=True)
        
    st.markdown("---")
    st.markdown("### 3. Feature Correlations")
    st.markdown("A heatmap showing linear correlation coefficients between all numerical features. Notice the strong correlation between smoking and charges.")
    if os.path.exists('correlation_heatmap.png'):
        st.image('correlation_heatmap.png', use_container_width=True)

with tab3:
    st.markdown("<h2>📚 Academic Analysis & ML Pipeline</h2>", unsafe_allow_html=True)
    st.markdown("""
    This section outlines the rigorous academic methodologies applied to prepare the data, address statistical violations, and evaluate the final model.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 1. Statsmodels OLS Summary")
        st.markdown("A standard Ordinary Least Squares (OLS) regression provides critical statistical significance (p-values) and confidence intervals for each baseline feature.")
        if os.path.exists('ols_summary.csv'):
            ols_df = pd.read_csv('ols_summary.csv', index_col=0)
            def highlight_pval(row):
                if 'p-Value' in row and row['p-Value'] < 0.05:
                    return ['background-color: rgba(0, 230, 118, 0.3)'] * len(row)
                return [''] * len(row)
            styled_df = ols_df.style.apply(highlight_pval, axis=1)
            st.dataframe(styled_df, use_container_width=True)
            st.markdown("🟢 *Green rows = statistically significant (p < 0.05)*")
            
        st.markdown("### 2. Log Transformation of Target Variable")
        st.markdown("""
        Medical insurance charges are typically heavily right-skewed. To satisfy the normality assumption of regression algorithms and prevent extreme values from overly influencing the model, a **Log Transformation (`np.log1p`)** was applied to the `charges` variable.
        """)
        
        st.markdown("### 3. Variance Inflation Factor (VIF)")
        st.markdown("""
        VIF was calculated to detect **Multicollinearity**. A score > 5 indicates problematic multicollinearity.
        """)
        if os.path.exists('vif_data.csv'):
            vif_df = pd.read_csv('vif_data.csv')
            st.dataframe(vif_df, use_container_width=True)
            
    with col2:
        st.markdown("### 4. Advanced Diagnostics")
        st.markdown("Using `statsmodels`, we evaluated deeper theoretical metrics:")
        if os.path.exists('advanced_diagnostics.json'):
            with open('advanced_diagnostics.json', 'r') as f:
                diag = json.load(f)
            st.markdown(f"""
            - **AIC (Akaike Information Criterion)**: `{diag['aic']:.2f}`
            - **BIC (Bayesian Information Criterion)**: `{diag['bic']:.2f}`
            - **Cook's Distance (Influential Outliers)**: Detected **{diag['influential_points']}** highly influential points out of {diag['total_observations']} observations (using a rigorous `4/n` threshold).
            """)

        st.markdown("### 5. Polynomial Features & LR Coefficients")
        st.markdown("""
        To capture non-linear relationships, **Polynomial Features** (e.g., BMI²) were engineered. Below are the top 10 most impactful coefficients driving the Linear Regression model:
        """)
        if os.path.exists('lr_top10_coef.csv'):
            lr_coef = pd.read_csv('lr_top10_coef.csv')
            st.dataframe(lr_coef, use_container_width=True)

        st.markdown("### 6. Feature Importance Insight")
        if os.path.exists('feature_importance.csv'):
            feat_df = pd.read_csv('feature_importance.csv')
            st.markdown("""
            **Smoking** is unambiguously the most important feature driving medical costs.
            **BMI and age** are also significant contributors.
            """)
            st.bar_chart(feat_df.set_index('Feature'), use_container_width=True)

    st.markdown("---")
    st.markdown("### 7. Residual Analysis & Q-Q Plot")
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        if os.path.exists('residual_plot.png'):
            st.image('residual_plot.png', caption="Residuals vs Predicted (Random errors indicate good fit)", use_container_width=True)
    with res_col2:
        if os.path.exists('qq_plot.png'):
            st.image('qq_plot.png', caption="Q-Q Plot of Residuals (Checking for normality)", use_container_width=True)
            
    st.markdown("---")
    
    st.markdown("### 8. Model Comparison")
    
    cv_html = ""
    if cv_results:
        lr_cv = cv_results.get("Linear Regression", {})
        rf_cv = cv_results.get("Random Forest", {})
        
        cv_html = f"""
        <div class='highlight-box' style='border-left-color: #fca311;'>
            <strong>Cross-Validation Results (5-Fold):</strong><br>
            Cross-validation provides more reliable evaluation by testing the model across multiple data splits instead of relying on one train-test split.<br><br>
            <strong>Linear Regression:</strong> Mean R² = {lr_cv.get('Mean R2', 0):.4f} (±{lr_cv.get('Std R2', 0):.4f}) | Mean RMSE = ${lr_cv.get('Mean RMSE', 0):,.2f} (±${lr_cv.get('Std RMSE', 0):,.2f})<br>
            <strong>Random Forest:</strong> Mean R² = {rf_cv.get('Mean R2', 0):.4f} (±{rf_cv.get('Std R2', 0):.4f}) | Mean RMSE = ${rf_cv.get('Mean RMSE', 0):,.2f} (±${rf_cv.get('Std RMSE', 0):,.2f})
        </div>
        """
    
    tuning_html = ""
    if tuning_results:
        best_p = tuning_results.get("best_params", {})
        tuning_html = f"""
        <div class='highlight-box' style='border-left-color: #00e676;'>
            <strong>Random Forest Hyperparameter Tuning:</strong><br>
            Using RandomizedSearchCV, the best hyperparameters found were:<br>
            <code>n_estimators: {best_p.get('n_estimators')}</code> | <code>max_depth: {best_p.get('max_depth')}</code> | <code>min_samples_split: {best_p.get('min_samples_split')}</code> | <code>min_samples_leaf: {best_p.get('min_samples_leaf')}</code><br><br>
            <em>Why does tuning help?</em> It optimizes the internal structure of the decision trees, preventing overfitting while maximizing predictive accuracy.
        </div>
        """
        
    st.markdown(cv_html + tuning_html, unsafe_allow_html=True)
    
    comparison_html = f"""
    <style>
    .comparison-card {{
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 25px;
        margin-top: 10px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }}
    .comp-table {{
        width: 100%;
        border-collapse: collapse;
        margin-bottom: 20px;
    }}
    .comp-table th, .comp-table td {{
        padding: 14px 18px;
        text-align: left;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 1.15rem;
        font-weight: 500;
        color: #ffffff;
    }}
    .comp-table th {{
        color: #4facfe;
        font-size: 1.1rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        border-bottom: 2px solid rgba(79, 172, 254, 0.3);
    }}
    .comp-table tr:last-child td {{
        border-bottom: none;
    }}
    .highlight-row {{
        background-color: rgba(0, 242, 254, 0.1);
        border-left: 4px solid #00f2fe;
    }}
    .highlight-row td {{
        color: #00f2fe;
        font-weight: 700;
    }}
    .conclusion-text {{
        font-size: 1.15rem;
        color: #e2e8f0;
        font-weight: 400;
        line-height: 1.6;
        margin-top: 15px;
        padding-left: 15px;
        border-left: 4px solid #fca311;
        background: rgba(255, 255, 255, 0.03);
        padding: 15px;
        border-radius: 0 8px 8px 0;
    }}
    </style>
    <div class="comparison-card">
        <table class="comp-table">
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Final Test R² Score</th>
                    <th>Final Test RMSE</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Linear Regression (Poly)</td>
                    <td>~0.8547</td>
                    <td>~$4,749.03</td>
                </tr>
                <tr class="highlight-row">
                    <td>Tuned Random Forest ⭐</td>
                    <td>~{metrics['r2']:.4f}</td>
                    <td>~${metrics['rmse']:,.2f}</td>
                </tr>
            </tbody>
        </table>
        <div class="conclusion-text">
            <strong>Conclusion:</strong> Random Forest significantly outperformed Linear Regression due to its ability to capture complex, non-linear relationships.
        </div>
    </div>
    """
    st.markdown(comparison_html, unsafe_allow_html=True)

    st.markdown("### 🎯 Final Conclusion & Recommendation")
    st.markdown("""
    - **Superior Model**: The Tuned Random Forest Regressor is the optimal model for this dataset.
    - **Why**: It naturally handles non-linear capabilities and the complex interplay between variables like smoking and BMI, easily outperforming Linear Regression.
    - **Real-World Implication**: This helps insurers estimate fair, risk-adjusted premiums, and empowers patients to understand exactly how lifestyle choices directly impact their financial healthcare burden.
    """)

with tab4:
    st.markdown("<h2>👶 Beginner's Guide to Insurance Prediction</h2>", unsafe_allow_html=True)
    st.markdown("""
    ### What does "Insurance Prediction" mean?
    Imagine you are buying car insurance. If you have a history of accidents, the insurance company will charge you more because they take on more risk. Medical insurance works similarly. 
    
    This Artificial Intelligence tool looks at a person's basic details (like their age, weight, and whether they smoke) and tries to **predict how much their medical bills will cost** for the year. This helps insurance companies set a fair price (premium) for coverage.
    
    ---
    
    ### How do different factors affect your costs?
    
    #### 🚬 Smoking: The Biggest Factor
    Smoking is the number one driver of high medical costs. Why? Because smoking is linked to many serious, long-term health issues like lung cancer and heart disease. If you smoke, the AI predicts a much higher cost because treatments for these diseases are very expensive.
    
    #### ⚖️ BMI (Body Mass Index): The Weight Factor
    BMI is a measure of body fat based on height and weight. A very high BMI (usually over 30, which is considered obese) can lead to health problems like diabetes or joint issues. Interestingly, the AI found that **having a high BMI is especially expensive if the person is also a smoker**. 
    
    #### 👤 Age: The Universal Rule
    As we get older, our bodies naturally require more medical maintenance. We might need more checkups, medications, or treatments. Therefore, insurance costs slowly but steadily increase as you age.
    
    ---
    
    ### How does the AI work? (In Simple Terms)
    We didn't just give the AI rules to follow. Instead, we showed it thousands of past examples of people's health data and their medical bills. The AI played a massive game of "spot the pattern." 
    
    It eventually learned rules like: *"Oh, whenever I see 'Smoker = Yes', the medical bill is usually much higher!"* 
    
    The final model we use, called **Random Forest**, is essentially a group of hundreds of "decision trees" voting together to make the most accurate prediction possible.
    """)
