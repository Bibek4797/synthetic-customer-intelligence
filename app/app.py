"""
app/app.py
----------
Synthetic Customer Intelligence Platform — Streamlined Production Dashboard.

Focused 5-section interactive presentation dashboard:
1. 📌 Real Customer Data & Overview
2. 🧠 Generative Models (VAE, CTGAN, Diffusion)
3. 🔍 Synthetic Data Comparison (Fidelity & Distribution)
4. ⚡ Downstream Utility & Segmentation
5. 🏆 Final Evidence-Based Comparison

Loads pre-computed experimental artifacts via @st.cache_data without model retraining.
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Page Config
st.set_page_config(
    page_title="Synthetic Customer Intelligence Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
style_path = os.path.join(os.path.dirname(__file__), "style.css")
if os.path.exists(style_path):
    with open(style_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ----------------------------------------------------
# CACHED DATA LOADERS
# ----------------------------------------------------
@st.cache_data
def load_all_data():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    
    def safe_load_csv(rel_path):
        full_path = os.path.join(base_dir, rel_path)
        if os.path.exists(full_path):
            return pd.read_csv(full_path)
        return None

    return {
        "real": safe_load_csv("data/processed/telco_churn_cleaned.csv"),
        "vae": safe_load_csv("data/synthetic/vae_synthetic.csv"),
        "ctgan": safe_load_csv("data/synthetic/ctgan_synthetic.csv"),
        "diffusion": safe_load_csv("data/synthetic/diffusion_synthetic.csv"),
        "quality": safe_load_csv("experiments/synthetic_quality_results.csv"),
        "downstream": safe_load_csv("experiments/downstream_results.csv"),
        "seg_summary": safe_load_csv("experiments/segmentation_summary.csv"),
        "seg_profiles": safe_load_csv("experiments/segmentation_profiles.csv"),
        "privacy": safe_load_csv("experiments/privacy_results.csv"),
        "final_comparison": safe_load_csv("experiments/final_model_comparison.csv")
    }

data = load_all_data()

# Sidebar Navigation
st.sidebar.title("🤖 Customer Intelligence")
st.sidebar.markdown("**Generative AI Benchmarking Platform**")
st.sidebar.markdown("---")

nav = st.sidebar.radio(
    "Select Focused View:",
    [
        "📌 Real Customer Data & Overview",
        "🧠 Generative Models (VAE, CTGAN, Diffusion)",
        "🔍 Synthetic Data Comparison (Fidelity & Distribution)",
        "⚡ Downstream Utility & Segmentation",
        "🏆 Final Evidence-Based Comparison"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Dataset**: IBM Telco Churn (7,043 rows x 20 cols)\n\n"
    "**Models**: VAE, CTGAN, Diffusion (DDPM)\n\n"
    "**Test Set**: Fixed Held-out Real Test Set (n=1,409)"
)

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
if data["real"] is not None:
    cat_cols = [c for c in data["real"].columns if c not in num_cols + ["Churn"]]
else:
    cat_cols = []

# ----------------------------------------------------
# SECTION 1: REAL CUSTOMER DATA & OVERVIEW
# ----------------------------------------------------
if nav == "📌 Real Customer Data & Overview":
    st.markdown('<div class="main-header">Synthetic Customer Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Evaluating VAE, CTGAN, and Diffusion for Enterprise Customer Data Generation</div>', unsafe_allow_html=True)
    
    df_real = data["real"]
    if df_real is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Real Observations", f"{len(df_real):,}", "IBM Telco Churn")
        c2.metric("Total Features", f"{df_real.shape[1]}", "3 Continuous, 16 Categorical")
        c3.metric("Churn Rate", f"{df_real['Churn'].mean()*100:.2f}%", "26.54% Target Imbalance")
        c4.metric("Privacy Guarantee", "0 Exact Duplicates", "MIA ROC-AUC ~0.49")
        
        st.markdown("---")
        st.subheader("🎯 Primary Research Questions")
        st.markdown("""
        1. **Motivation**: *Why do we need synthetic customer data?* (Privacy protection, GDPR compliance, instant sandbox data access).
        2. **Generative Modeling**: *How do VAE, CTGAN, and Diffusion generate tabular customer data?*
        3. **Statistical Fidelity**: *How similar is the synthetic data to real customer data?* (KS test, Wasserstein distance, Cramér's V).
        4. **Downstream Utility**: *Is the synthetic data actually useful for downstream ML and customer segmentation?* ($TSTR$ evaluation).
        """)
        
        st.markdown("---")
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("Continuous Feature Distributions")
            selected_num = st.selectbox("Select Continuous Feature:", num_cols)
            fig_num = px.histogram(
                df_real, x=selected_num, color="Churn",
                marginal="box", barmode="overlay", opacity=0.7,
                color_discrete_map={0: "#3B82F6", 1: "#EF4444"},
                title=f"Real Data: {selected_num} Distribution by Churn"
            )
            st.plotly_chart(fig_num, use_container_width=True)
            
        with col_right:
            st.subheader("Categorical Feature Frequencies")
            selected_cat = st.selectbox("Select Categorical Feature:", cat_cols)
            cat_counts = df_real.groupby([selected_cat, "Churn"]).size().reset_index(name="Count")
            fig_cat = px.bar(
                cat_counts, x=selected_cat, y="Count", color="Churn",
                barmode="group", color_discrete_map={0: "#3B82F6", 1: "#EF4444"},
                title=f"Real Data: {selected_cat} Frequencies by Churn"
            )
            st.plotly_chart(fig_cat, use_container_width=True)

# ----------------------------------------------------
# SECTION 2: GENERATIVE MODELS
# ----------------------------------------------------
elif nav == "🧠 Generative Models (VAE, CTGAN, Diffusion)":
    st.markdown('<div class="main-header">Generative Architecture Paradigms</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Mathematical Formulation & Tabular Adaptation Strategies</div>', unsafe_allow_html=True)
    
    selected_model = st.radio("Select Generative Paradigm:", ["VAE (Variational Autoencoder)", "CTGAN (Conditional GAN)", "Tabular Diffusion (DDPM)"], horizontal=True)
    
    st.markdown("---")
    
    if "VAE" in selected_model:
        st.subheader("Variational Autoencoder (Tabular VAE)")
        st.markdown("""
        - **Encoder**: Maps input vector $\\mathbf{x} \\in \\mathbb{R}^d$ to mean $\\boldsymbol{\\mu} \\in \\mathbb{R}^{16}$ and log-variance $\\log\\boldsymbol{\\sigma}^2 \\in \\mathbb{R}^{16}$.
        - **Reparameterization Trick**: $\\mathbf{z} = \\boldsymbol{\\mu} + \\boldsymbol{\\sigma} \\odot \\boldsymbol{\\epsilon}$ where $\\boldsymbol{\\epsilon} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$, allowing backpropagation through stochastic sampling.
        - **Decoder**: Multi-head decoder with Sigmoid output for continuous features and 16 independent Softmax heads for categoricals.
        - **Loss Function**: $\\mathcal{L}_{\\text{VAE}} = \\mathcal{L}_{\\text{Recon}} + \\beta \\cdot D_{\\text{KL}}(q_{\\phi}(\\mathbf{z} \\mid \\mathbf{x}) \\parallel \\mathcal{N}(\\mathbf{0}, \\mathbf{I}))$.
        """)
        st.info("💡 **Strength**: Ultra-fast single-pass sampling (1.2 s per 7,000 rows). Highest multi-way structural constraint pass rate (94.29%).")
        
    elif "CTGAN" in selected_model:
        st.subheader("Conditional Tabular GAN (CTGAN)")
        st.markdown("""
        - **Mode-Specific Normalization (VGM)**: Fits a 10-component Gaussian Mixture Model to non-Gaussian continuous features, decomposing each scalar into a mode index $\\boldsymbol{\\beta}$ and a normalized scalar offset $\\alpha \\in [-1, 1]$.
        - **Conditional Generator & Training-by-Sampling**: Generates conditional vector $\\mathbf{c}$ sampling categories inversely proportional to log frequency to prevent minority category collapse.
        - **Critic Architecture**: Unconstrained WGAN-GP Critic with Gradient Penalty ($\\lambda_{\\text{GP}} = 10.0$) enforcing 1-Lipschitz continuity.
        """)
        st.info("💡 **Strength**: Superior multi-modal continuous density preservation. Matches PCA + KMeans cluster boundaries best (0.2483 Silhouette score vs Real 0.2514).")
        
    else:
        st.subheader("Tabular Denoising Diffusion Probabilistic Model (DDPM)")
        st.markdown("""
        - **Forward Noise Addition**: Closed-form noisy sample generation at step $t \\in [1, 1000]$:
          $$\\mathbf{x}_t = \\sqrt{\\bar{\\alpha}_t} \\mathbf{x}_0 + \\sqrt{1 - \\bar{\\alpha}_t} \\boldsymbol{\\epsilon}, \\quad \\boldsymbol{\\epsilon} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$$
        - **Denoising Neural Network**: Deep Residual MLP $\\boldsymbol{\\epsilon}_{\\theta}(\\mathbf{x}_t, t)$ with sinusoidal time step embeddings predicting added Gaussian noise $\\boldsymbol{\\epsilon}$.
        - **Reverse Ancestral Sampling Loop**: Iterative 1,000-step reverse denoising loop $T \\to 0$ starting from pure Gaussian noise $\\mathbf{x}_T \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$.
        """)
        st.info("💡 **Strength**: Highest overall joint correlation preservation ($MAE = 0.0225$) and superior downstream predictive utility ($TSTR$ ROC-AUC 0.8362).")

# ----------------------------------------------------
# SECTION 3: SYNTHETIC DATA COMPARISON (FIDELITY)
# ----------------------------------------------------
elif nav == "🔍 Synthetic Data Comparison (Fidelity & Distribution)":
    st.markdown('<div class="main-header">Synthetic Data Fidelity Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Statistical Similarity, Marginal Distributions & Correlation Matrices</div>', unsafe_allow_html=True)
    
    comp_model = st.selectbox("Select Synthetic Model for Distribution Overlay:", ["VAE", "CTGAN", "Diffusion"])
    model_key = comp_model.lower()
    
    df_real = data["real"]
    df_syn = data[model_key]
    
    if df_real is not None and df_syn is not None:
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Continuous Distribution Overlay")
            feat_num = st.selectbox("Continuous Feature:", num_cols, key="num_comp")
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=df_real[feat_num], name="Real Data", opacity=0.6, marker_color="#3B82F6", histnorm="probability density"))
            fig.add_trace(go.Histogram(x=df_syn[feat_num], name=f"{comp_model} Synthetic", opacity=0.6, marker_color="#10B981", histnorm="probability density"))
            fig.update_layout(barmode="overlay", title=f"KDE Density: {feat_num} (Real vs {comp_model})", xaxis_title=feat_num, yaxis_title="Density")
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("Categorical Proportions Comparison")
            feat_cat = st.selectbox("Categorical Feature:", cat_cols, key="cat_comp")
            p_real = df_real[feat_cat].value_counts(normalize=True).reset_index(name="Real")
            p_syn = df_syn[feat_cat].value_counts(normalize=True).reset_index(name="Synthetic")
            m_cat = pd.merge(p_real, p_syn, on=feat_cat, how="outer").fillna(0.0)
            
            fig_cat_comp = px.bar(
                m_cat, x=feat_cat, y=["Real", "Synthetic"],
                barmode="group", title=f"Proportions: {feat_cat} (Real vs {comp_model})",
                color_discrete_sequence=["#3B82F6", "#10B981"]
            )
            st.plotly_chart(fig_cat_comp, use_container_width=True)

    if data["quality"] is not None:
        st.markdown("---")
        st.subheader("Core Statistical Fidelity Metrics")
        q_df = data["quality"]
        st.dataframe(q_df[["Model", "Avg_KS_Stat", "Avg_Wasserstein", "Pearson_L1_MAE", "Avg_TVD", "Validity_Score", "Detector_ROC_AUC"]].style.highlight_min(subset=["Avg_KS_Stat", "Avg_Wasserstein", "Pearson_L1_MAE"], color="#DCFCE7"), use_container_width=True)

# ----------------------------------------------------
# SECTION 4: DOWNSTREAM UTILITY & SEGMENTATION
# ----------------------------------------------------
elif nav == "⚡ Downstream Utility & Segmentation":
    st.markdown('<div class="main-header">Downstream Predictive Utility & Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Testing Machine Learning Performance on Held-out Real Test Set (n=1,409) & Business Personas</div>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["⚡ Downstream ML Utility (TRTR vs TSTR)", "🎯 Customer Segmentation ($k=4$ KMeans)"])
    
    with tab1:
        if data["downstream"] is not None:
            d_df = data["downstream"]
            model_choice = st.selectbox("Filter Classifier Architecture:", ["RandomForest", "LogisticRegression", "HistGradientBoosting", "DecisionTree"])
            sub_d = d_df[d_df["Model"] == model_choice]
            
            st.subheader(f"Downstream Metrics for {model_choice} Across 7 Regimes")
            st.dataframe(sub_d[["Regime", "Train_Size", "Test_Accuracy", "Test_F1", "Test_ROC_AUC", "Test_PR_AUC", "Test_Recall"]].style.highlight_max(subset=["Test_ROC_AUC", "Test_F1", "Test_Recall"], color="#DCFCE7"), use_container_width=True)
            
            fig_down = px.bar(
                sub_d, x="Regime", y="Test_ROC_AUC", color="Regime",
                text="Test_ROC_AUC", title=f"Test ROC-AUC Performance on Real Test Set ({model_choice})"
            )
            fig_down.update_layout(yaxis_range=[0.70, 0.90])
            st.plotly_chart(fig_down, use_container_width=True)
            
    with tab2:
        if data["seg_summary"] is not None and data["seg_profiles"] is not None:
            s_sum = data["seg_summary"]
            s_prof = data["seg_profiles"]
            
            st.subheader("Segmentation Summary & Silhouette Scores")
            st.dataframe(s_sum, use_container_width=True)
            
            fig_seg = px.bar(
                s_prof, x="Persona", y="Percentage", color="Dataset",
                barmode="group", title="Business Persona Proportion Comparison Across Datasets (%)"
            )
            st.plotly_chart(fig_seg, use_container_width=True)
            
            st.subheader("Persona Cluster Profiles")
            st.dataframe(s_prof[["Dataset", "Persona", "Size", "Percentage", "Churn_Rate_Pct", "Tenure_Mean", "MonthlyCharges_Mean"]], use_container_width=True)

# ----------------------------------------------------
# SECTION 5: FINAL EVIDENCE-BASED COMPARISON
# ----------------------------------------------------
elif nav == "🏆 Final Evidence-Based Comparison":
    st.markdown('<div class="main-header">Final Model Comparison & Production Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Empirical Synthesis Across Fidelity, Downstream Utility, Privacy, and Computational Cost</div>', unsafe_allow_html=True)
    
    if data["final_comparison"] is not None:
        f_df = data["final_comparison"]
        st.subheader("Empirical Multi-Metric Comparison Matrix")
        st.dataframe(f_df, use_container_width=True)
        
        st.markdown("---")
        
        st.subheader("📌 Enterprise Production Recommendations")
        
        col_x, col_y, col_z = st.columns(3)
        
        with col_x:
            st.success("### 🥇 Tabular Diffusion (DDPM)\n\n"
                       "**Best For**: Offline Data Augmentation & High-Accuracy Analytics.\n\n"
                       "- Lowest continuous KS stat (0.1356) and Pearson MAE (0.0225).\n"
                       "- Best TSTR ROC-AUC (0.8362).\n"
                       "- Boosts downstream churner recall by +6.15%.")
                       
        with col_y:
            st.warning("### 🥈 CTGAN (Conditional GAN)\n\n"
                       "**Best For**: Customer Segmentation & Micro-Clustering.\n\n"
                       "- Matches Real data Silhouette score (0.2483 vs Real 0.2514).\n"
                       "- Mode-Specific Normalization preserves non-Gaussian continuous peaks.\n"
                       "- Fast 1-pass inference (4.5 s).")
                       
        with col_z:
            st.info("### 🥉 VAE (Variational Autoencoder)\n\n"
                    "**Best For**: Ultra Low-Latency Synthetic Data APIs.\n\n"
                    "- Fastest single-pass sampling (1.2 s per 7,000 rows).\n"
                    "- Highest multi-way structural constraint pass rate (94.29%).\n"
                    "- Safest empirical privacy profile.")
