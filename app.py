"""
Procurement Intelligence Dashboard
Supply Chain Capstone Project — EMMa Dataset
Author: Katharine | May 2026

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Procurement Intelligence Platform",
    page_icon="📦",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #028090; margin-bottom: 0; }
    .sub-header { font-size: 1.1rem; color: #5A7A7D; margin-top: 0; }
    .metric-card { background: #F0F7F7; border-radius: 10px; padding: 1.2rem; text-align: center; }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #028090; }
    .metric-label { font-size: 0.85rem; color: #5A7A7D; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the cleaned dataset."""
    # Try multiple possible paths
    paths = [
        'emma_cleaned.csv',
        os.path.join(os.path.dirname(__file__), 'emma_cleaned.csv'),
    ]
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            return df
    st.error("Could not find emma_cleaned.csv. Please place it in the same folder as app.py.")
    st.stop()


@st.cache_resource
def train_models(df):
    """Train all models and return them with scalers."""
    # Identify review column
    review_col = 'rating_count' if 'rating_count' in df.columns else 'total_reviews'
    
    # ── Recreate derived columns ─────────────────────────────────────────────
    df['is_popular'] = (df[review_col].fillna(0) > df[review_col].fillna(0).median()).astype(int)
    
    material_keywords = ['cotton', 'polyester', 'leather', 'nylon', 'rubber', 'plastic',
                         'metal', 'steel', 'aluminum', 'wood', 'glass', 'silicone',
                         'ceramic', 'fabric', 'wool', 'synthetic', 'copper', 'brass']
    text_combined = df['features'].fillna('') + ' ' + df['description'].fillna('')
    df['has_material_mention'] = text_combined.str.lower().str.contains(
        '|'.join(material_keywords), na=False).astype(int)
    
    if 'text_richness' not in df.columns:
        df['text_richness'] = df['title'].str.len() + df['features_len'].fillna(0) + df['description_len'].fillna(0)
    if 'title_word_count' not in df.columns:
        df['title_word_count'] = df['title'].str.split().str.len()
    if 'has_features' not in df.columns:
        df['has_features'] = (df['features_len'] > 0).astype(int)
    if 'has_description' not in df.columns:
        df['has_description'] = (df['description_len'] > 0).astype(int)
    if 'log_price' not in df.columns:
        df['log_price'] = np.log1p(df['price'])
    
    for col in ['has_features', 'has_description', 'has_material_mention']:
        df[col] = df[col].astype(int)
    
    # ── Task A: Price Prediction ─────────────────────────────────────────────
    FEATURES_A = ['mass', 'num_images', 'text_richness', 'title_word_count',
                  'avg_rating', review_col, 'has_description', 'has_features',
                  'has_material_mention']
    FEATURES_A = [f for f in FEATURES_A if f in df.columns]
    
    df_A = df.dropna(subset=['log_price', 'mass']).copy()
    X_A = df_A[FEATURES_A].fillna(0).astype(float)
    y_A = df_A['log_price'].astype(float)
    
    X_train_A, X_test_A, y_train_A, y_test_A = train_test_split(X_A, y_A, test_size=0.2, random_state=42)
    
    model_A = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=4, random_state=42, n_jobs=-1)
    model_A.fit(X_train_A, y_train_A)
    r2_A = r2_score(y_test_A, model_A.predict(X_test_A))
    
    # ── Task B: Category Classification ──────────────────────────────────────
    top_cats = df['cat_top'].value_counts().head(10).index
    df_B = df[df['cat_top'].isin(top_cats)].copy()
    
    FEATURES_B = ['mass', 'num_images', 'text_richness', 'title_word_count',
                  'has_material_mention', 'has_description', 'has_features']
    FEATURES_B = [f for f in FEATURES_B if f in df.columns]
    
    X_B = df_B[FEATURES_B].fillna(0).astype(float)
    le_B = LabelEncoder()
    y_B = le_B.fit_transform(df_B['cat_top'])
    
    X_train_B, X_test_B, y_train_B, y_test_B = train_test_split(X_B, y_B, test_size=0.2, stratify=y_B, random_state=42)
    
    model_B = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model_B.fit(X_train_B, y_train_B)
    acc_B = accuracy_score(y_test_B, model_B.predict(X_test_B))
    
    # ── Task C: Popularity Prediction ────────────────────────────────────────
    FEATURES_C = ['price', 'mass', 'num_images', 'text_richness',
                  'has_material_mention', 'features_len', 'description_len']
    FEATURES_C = [f for f in FEATURES_C if f in df.columns]
    
    df_C = df.dropna(subset=[review_col]).copy()
    X_C = df_C[FEATURES_C].fillna(0).astype(float)
    y_C = df_C['is_popular'].astype(int)
    
    X_train_C, X_test_C, y_train_C, y_test_C = train_test_split(X_C, y_C, test_size=0.2, stratify=y_C, random_state=42)
    
    scaler_C = StandardScaler()
    X_train_C_sc = scaler_C.fit_transform(X_train_C)
    X_test_C_sc = scaler_C.transform(X_test_C)
    
    model_C = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    model_C.fit(X_train_C, y_train_C)
    acc_C = accuracy_score(y_test_C, model_C.predict(X_test_C))
    
    return {
        'model_A': model_A, 'features_A': FEATURES_A, 'r2_A': r2_A,
        'model_B': model_B, 'features_B': FEATURES_B, 'le_B': le_B, 'acc_B': acc_B,
        'model_C': model_C, 'features_C': FEATURES_C, 'scaler_C': scaler_C, 'acc_C': acc_C,
        'df': df,
    }


# ── Load data and models ─────────────────────────────────────────────────────
df = load_data()
models = train_models(df.copy())

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/supply-chain.png", width=60)
st.sidebar.markdown("## Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Dashboard",
    "💰 Price Predictor",
    "📂 Category Classifier",
    "🔥 Popularity Predictor",
    "📊 Data Explorer",
])

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown('<p class="main-header">📦 Procurement Intelligence Platform</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Multimodal ML for automated supplier categorization & price prediction</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Products", f"{len(models['df']):,}")
    with col2:
        st.metric("Price Prediction R²", f"{models['r2_A']:.3f}")
    with col3:
        st.metric("Category Accuracy", f"{models['acc_B']:.1%}")
    with col4:
        st.metric("Popularity Accuracy", f"{models['acc_C']:.1%}")
    
    st.markdown("---")
    
    # Overview charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Price Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(models['df']['price'].clip(upper=models['df']['price'].quantile(0.95)), 
                bins=40, color='#028090', edgecolor='white', alpha=0.8)
        ax.set_xlabel('Price ($)')
        ax.set_ylabel('Count')
        ax.axvline(models['df']['price'].median(), color='red', linestyle='--', 
                   label=f'Median: ${models["df"]["price"].median():.2f}')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Top 10 Categories")
        fig, ax = plt.subplots(figsize=(8, 4))
        cat_counts = models['df']['cat_top'].value_counts().head(10)
        ax.barh(range(len(cat_counts)), cat_counts.values, color='#00A896', alpha=0.8)
        ax.set_yticks(range(len(cat_counts)))
        ax.set_yticklabels([f'Category {c}' for c in cat_counts.index])
        ax.set_xlabel('Count')
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Model performance summary
    st.markdown("---")
    st.subheader("Model Performance Summary")
    
    summary = pd.DataFrame({
        'Task': ['Price Prediction', 'Category Classification', 'Popularity Prediction'],
        'Model': ['Random Forest Regressor', 'Random Forest Classifier', 'Gradient Boosting Classifier'],
        'Metric': ['R² Score', 'Accuracy', 'Accuracy'],
        'Score': [f"{models['r2_A']:.4f}", f"{models['acc_B']:.4f}", f"{models['acc_C']:.4f}"],
        'Business Use': [
            'Estimate fair prices for supplier negotiation',
            'Automate product categorization for procurement',
            'Identify high-demand products for sourcing priority',
        ]
    })
    st.dataframe(summary, width='stretch', hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PRICE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💰 Price Predictor":
    st.markdown('<p class="main-header">💰 Price Prediction</p>', unsafe_allow_html=True)
    st.markdown("Enter product attributes to estimate fair market price.")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        mass = st.number_input("Product Mass (kg)", min_value=0.0, max_value=100.0, value=0.5, step=0.1)
        num_images = st.slider("Number of Images", 1, 15, 3)
        avg_rating = st.slider("Average Rating", 0.0, 5.0, 4.0, 0.1)
    
    with col2:
        review_col = 'rating_count' if 'rating_count' in models['features_A'] else 'total_reviews'
        rating_count = st.number_input("Number of Reviews", min_value=0, max_value=10000, value=10)
        text_richness = st.slider("Text Richness (total text length)", 0, 2000, 500)
        title_word_count = st.slider("Title Word Count", 1, 30, 8)
    
    has_description = st.checkbox("Has Description", value=True)
    has_features = st.checkbox("Has Features", value=True)
    has_material = st.checkbox("Mentions Materials", value=False)
    
    if st.button("🔮 Predict Price", type="primary"):
        input_data = pd.DataFrame([{
            'mass': mass, 'num_images': num_images, 'text_richness': text_richness,
            'title_word_count': title_word_count, 'avg_rating': avg_rating,
            review_col: rating_count,
            'has_description': int(has_description), 'has_features': int(has_features),
            'has_material_mention': int(has_material),
        }])
        
        # Ensure column order matches training
        input_data = input_data[models['features_A']]
        
        log_pred = models['model_A'].predict(input_data)[0]
        price_pred = np.expm1(log_pred)
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Estimated Price", f"${price_pred:.2f}")
        with col2:
            st.metric("Log Price", f"{log_pred:.3f}")
        with col3:
            st.metric("Model R²", f"{models['r2_A']:.4f}")
        
        st.info(f"💡 A procurement officer can use this estimate as a benchmark when negotiating with suppliers. "
                f"Products with mass {mass}kg typically fall in this price range.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CATEGORY CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Category Classifier":
    st.markdown('<p class="main-header">📂 Category Classification</p>', unsafe_allow_html=True)
    st.markdown("Predict which product category an item belongs to.")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        mass = st.number_input("Product Mass (kg)", min_value=0.0, max_value=100.0, value=0.5, step=0.1)
        num_images = st.slider("Number of Images", 1, 15, 3)
        text_richness = st.slider("Text Richness", 0, 2000, 500)
    with col2:
        title_word_count = st.slider("Title Word Count", 1, 30, 8)
        has_material = st.checkbox("Mentions Materials", value=False)
        has_desc = st.checkbox("Has Description", value=True)
        has_feat = st.checkbox("Has Features", value=True)
    
    if st.button("🏷️ Predict Category", type="primary"):
        input_data = pd.DataFrame([{
            'mass': mass, 'num_images': num_images, 'text_richness': text_richness,
            'title_word_count': title_word_count, 'has_material_mention': int(has_material),
            'has_description': int(has_desc), 'has_features': int(has_feat),
        }])
        
        input_data = input_data[models['features_B']]
        
        pred_enc = models['model_B'].predict(input_data)[0]
        pred_cat = models['le_B'].inverse_transform([pred_enc])[0]
        proba = models['model_B'].predict_proba(input_data)[0]
        
        st.markdown("---")
        st.metric("Predicted Category", f"Category {pred_cat}")
        st.metric("Confidence", f"{max(proba)*100:.1f}%")
        
        # Show top 3 probabilities
        top_idx = np.argsort(proba)[-3:][::-1]
        top_cats = models['le_B'].inverse_transform(top_idx)
        top_probs = proba[top_idx]
        
        st.subheader("Top 3 Predictions")
        for cat, prob in zip(top_cats, top_probs):
            st.progress(float(prob), text=f"Category {cat}: {prob*100:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POPULARITY PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔥 Popularity Predictor":
    st.markdown('<p class="main-header">🔥 Popularity Prediction</p>', unsafe_allow_html=True)
    st.markdown("Predict whether a product will be popular (above-median reviews).")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        price = st.number_input("Price ($)", min_value=0.0, max_value=10000.0, value=25.0, step=1.0)
        mass = st.number_input("Mass (kg)", min_value=0.0, max_value=100.0, value=0.5, step=0.1)
        num_images = st.slider("Number of Images", 1, 15, 3)
    with col2:
        text_richness = st.slider("Text Richness", 0, 2000, 500)
        features_len = st.slider("Features Text Length", 0, 1000, 200)
        description_len = st.slider("Description Text Length", 0, 2000, 500)
        has_material = st.checkbox("Mentions Materials", value=False)
    
    if st.button("🔥 Predict Popularity", type="primary"):
        input_data = pd.DataFrame([{
            'price': price, 'mass': mass, 'num_images': num_images,
            'text_richness': text_richness, 'has_material_mention': int(has_material),
            'features_len': features_len, 'description_len': description_len,
        }])
        
        input_data = input_data[models['features_C']]
        
        pred = models['model_C'].predict(input_data)[0]
        proba = models['model_C'].predict_proba(input_data)[0]
        
        st.markdown("---")
        if pred == 1:
            st.success(f"🔥 **HIGH POPULARITY** — This product is predicted to be popular! (Confidence: {proba[1]*100:.1f}%)")
        else:
            st.warning(f"📉 **LOW POPULARITY** — This product may not generate high demand. (Confidence: {proba[0]*100:.1f}%)")
        
        st.info("💡 Procurement teams should prioritize sourcing popular products to meet demand and reduce inventory risk.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<p class="main-header">📊 Data Explorer</p>', unsafe_allow_html=True)
    st.markdown("Explore the EMMa dataset interactively.")
    st.markdown("---")
    
    # Upload or use default
    st.subheader("Dataset Overview")
    st.dataframe(models['df'].head(20), width='stretch')
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Column Statistics")
        selected_col = st.selectbox("Select column", models['df'].select_dtypes(include=[np.number]).columns)
        st.write(models['df'][selected_col].describe())
    
    with col2:
        st.subheader("Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        data = models['df'][selected_col].dropna()
        if len(data.unique()) > 20:
            ax.hist(data.clip(upper=data.quantile(0.95)), bins=40, color='#028090', edgecolor='white', alpha=0.8)
        else:
            data.value_counts().sort_index().plot(kind='bar', ax=ax, color='#028090', alpha=0.8)
        ax.set_title(f'{selected_col} Distribution')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Correlation explorer
    st.markdown("---")
    st.subheader("Feature Correlation")
    numeric_cols = models['df'].select_dtypes(include=[np.number]).columns.tolist()
    col_x = st.selectbox("X axis", numeric_cols, index=0)
    col_y = st.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols)-1))
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sample = models['df'].sample(min(3000, len(models['df'])), random_state=42)
    ax.scatter(sample[col_x], sample[col_y], alpha=0.3, s=10, color='#028090')
    ax.set_xlabel(col_x)
    ax.set_ylabel(col_y)
    corr = models['df'][col_x].corr(models['df'][col_y])
    ax.set_title(f'{col_x} vs {col_y} (r = {corr:.4f})')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Footer ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("**Capstone Project**")
st.sidebar.markdown("IOD — May 2026")
st.sidebar.markdown("Dataset: EMMa (Stanford)")
