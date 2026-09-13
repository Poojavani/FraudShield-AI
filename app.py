import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from textwrap import dedent


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


try:
    model = load_model()
    model_loaded = True
except Exception:
    model = None
    model_loaded = False


# Final selected threshold
THRESHOLD = 0.30


# Expected input features
REQUIRED_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.html(dedent("""
<style>

html, body {
    font-family: Arial, Helvetica, sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 90% 10%,
            rgba(102,126,234,0.09),
            transparent 25%
        ),
        radial-gradient(
            circle at 10% 80%,
            rgba(80,180,255,0.07),
            transparent 25%
        ),
        linear-gradient(
            135deg,
            #f7faff 0%,
            #ffffff 45%,
            #f7f8ff 100%
        );
}

.block-container {
    max-width: 1500px;
    padding-top: 1rem;
    padding-left: 2rem;
    padding-right: 2rem;
    padding-bottom: 3rem;
}


/* ============================================================
   SIDEBAR
   ============================================================ */

[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            #ffffff 0%,
            #f8faff 65%,
            #f1f5ff 100%
        );

    border-right: 1px solid #dfe7f5;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.4rem 1rem 1rem 1rem;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}

.sidebar-shield {
    width: 46px;
    height: 52px;

    background:
        linear-gradient(
            145deg,
            #2e6bea,
            #173b9b
        );

    clip-path: polygon(
        50% 0%,
        92% 15%,
        86% 65%,
        50% 100%,
        14% 65%,
        8% 15%
    );

    display: flex;
    align-items: center;
    justify-content: center;

    color: white;
    font-size: 23px;

    box-shadow:
        0 8px 20px rgba(37,91,211,0.22);
}

.sidebar-brand-name {
    font-size: 21px;
    font-weight: 800;
    color: #16386f;
}

.sidebar-tagline {
    font-size: 10px;
    color: #6880aa;

    margin-left: 58px;
    margin-top: -7px;
    margin-bottom: 28px;
}

.sidebar-nav-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    color: #8494b3;
    font-weight: 800;

    margin: 10px 0 8px 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 6px;
}

[data-testid="stSidebar"] label {
    border-radius: 12px;

    padding: 11px 10px !important;

    margin-bottom: 3px;

    color: #173968 !important;

    font-size: 15px !important;
    font-weight: 600 !important;

    transition: all 0.2s ease;
}

[data-testid="stSidebar"] label:hover {
    background: #eef3ff;
}

[data-testid="stSidebar"] label:has(input:checked) {
    background:
        linear-gradient(
            90deg,
            #e4eaff,
            #eef1ff
        );

    color: #284ee6 !important;

    box-shadow:
        inset 3px 0 0 #4b63e6;
}

[data-testid="stSidebar"] input {
    display: none;
}


/* MODEL CARD */

.sidebar-model-card {
    background: white;

    border: 1px solid #e0e7f4;

    border-radius: 15px;

    padding: 17px;

    margin-top: 14px;

    box-shadow:
        0 8px 22px rgba(41,66,120,0.06);
}

.sidebar-model-title {
    color: #7b8ba9;

    font-size: 11px;

    text-transform: uppercase;

    letter-spacing: 1px;

    font-weight: 800;

    margin-bottom: 8px;
}

.sidebar-model-name {
    color: #173968;

    font-size: 17px;

    font-weight: 800;
}

.sidebar-model-threshold {
    color: #637799;

    font-size: 13px;

    margin-top: 4px;
}

.model-online {
    display: inline-block;

    margin-top: 13px;

    background: #e8faf4;

    color: #079879;

    border: 1px solid #c9eee3;

    padding: 5px 11px;

    border-radius: 20px;

    font-size: 11px;

    font-weight: 700;
}


/* ============================================================
   TOP BAR
   ============================================================ */

.topbar {
    height: 42px;

    display: flex;

    align-items: center;

    justify-content: flex-end;

    gap: 18px;

    color: #193c73;

    margin-bottom: 8px;
}

.top-icon {
    font-size: 22px;
}

.profile {
    display: flex;

    align-items: center;

    gap: 9px;

    font-size: 13px;

    font-weight: 700;
}

.profile-circle {
    width: 35px;
    height: 35px;

    border-radius: 50%;

    background:
        linear-gradient(
            145deg,
            #d8ddff,
            #eceeff
        );

    display: flex;

    align-items: center;

    justify-content: center;

    color: #3945c9;

    font-size: 18px;
}


/* ============================================================
   HERO
   ============================================================ */

.hero {
    position: relative;

    overflow: hidden;

    background:
        radial-gradient(
            circle at 78% 35%,
            rgba(93,137,255,0.18),
            transparent 28%
        ),

        radial-gradient(
            circle at 65% 100%,
            rgba(163,102,255,0.15),
            transparent 30%
        ),

        linear-gradient(
            110deg,
            #eef6ff 0%,
            #f7f6ff 52%,
            #edf5ff 100%
        );

    border: 1px solid #dfe8f7;

    border-radius: 22px;

    min-height: 215px;

    padding: 38px 42px;

    margin-bottom: 30px;

    box-shadow:
        0 12px 35px rgba(38,70,130,0.08);
}

.hero-content {
    position: relative;

    z-index: 2;

    max-width: 680px;
}

.hero-title {
    font-size: 48px;

    line-height: 1.05;

    font-weight: 850;

    letter-spacing: -1.5px;

    color: #163a72;

    margin-bottom: 10px;
}

.hero-title span {
    color: #5148df;
}

.hero-subtitle {
    font-size: 21px;

    font-weight: 500;

    color: #244b88;

    margin-bottom: 15px;
}

.hero-description {
    font-size: 14px;

    line-height: 1.65;

    color: #61779f;

    max-width: 650px;
}

.hero-shield {
    position: absolute;

    right: 15%;

    top: 24px;

    font-size: 130px;

    filter:
        drop-shadow(
            0 15px 20px rgba(40,90,210,0.18)
        );

    opacity: 0.95;
}

.hero-feature {
    position: absolute;

    right: 25px;

    display: flex;

    align-items: center;

    gap: 9px;

    color: #28518d;

    font-size: 12px;

    font-weight: 600;
}

.hero-feature-icon {
    width: 35px;
    height: 35px;

    background: white;

    border-radius: 50%;

    display: flex;

    align-items: center;

    justify-content: center;

    box-shadow:
        0 4px 15px rgba(40,70,120,0.08);

    font-size: 17px;
}

.feature-one {
    top: 32px;
}

.feature-two {
    top: 94px;
}

.feature-three {
    top: 156px;
}


/* ============================================================
   PAGE HEADINGS
   ============================================================ */

.page-heading {
    display: flex;

    align-items: center;

    gap: 13px;

    margin-bottom: 4px;
}

.page-icon {
    font-size: 31px;
}

.page-title {
    font-size: 29px;

    font-weight: 800;

    color: #173b78;
}

.page-subtitle {
    color: #647da5;

    font-size: 14px;

    margin-left: 45px;

    margin-bottom: 22px;
}


/* ============================================================
   METRIC CARDS
   ============================================================ */

.metric-card {
    background: rgba(255,255,255,0.96);

    border: 1px solid #dfe7f5;

    border-radius: 17px;

    min-height: 150px;

    padding: 20px;

    box-shadow:
        0 7px 25px rgba(42,70,125,0.055);
}

.metric-top {
    display: flex;

    align-items: center;

    gap: 12px;
}

.metric-icon {
    width: 45px;
    height: 45px;

    border-radius: 50%;

    display: flex;

    align-items: center;

    justify-content: center;

    font-size: 20px;
}

.icon-blue {
    background: #e7f1ff;
}

.icon-red {
    background: #ffeaf0;
}

.icon-green {
    background: #e5faf4;
}

.icon-purple {
    background: #f0ebff;
}

.metric-label {
    color: #61789e;

    font-size: 13px;

    font-weight: 700;
}

.metric-value {
    color: #14386f;

    font-size: 30px;

    font-weight: 850;

    margin-top: 8px;
}

.metric-description {
    color: #8290aa;

    font-size: 11px;

    margin-top: 5px;
}


/* ============================================================
   GENERAL CARD
   ============================================================ */

.card {
    background: rgba(255,255,255,0.97);

    border: 1px solid #dfe7f4;

    border-radius: 17px;

    padding: 20px;

    box-shadow:
        0 7px 24px rgba(42,70,125,0.05);

    margin-bottom: 18px;
}

.card-title {
    color: #173b78;

    font-size: 18px;

    font-weight: 800;
}

.card-subtitle {
    color: #6c80a2;

    font-size: 12px;

    margin-top: 3px;

    margin-bottom: 12px;
}


/* ============================================================
   RECALL CARD
   ============================================================ */

.recall-card {
    background:
        linear-gradient(
            135deg,
            #eef7ff,
            #f3f1ff
        );

    border: 1px solid #dce6f7;

    border-radius: 17px;

    padding: 21px;

    min-height: 310px;
}

.recall-title {
    font-size: 19px;

    font-weight: 800;

    color: #173b78;

    margin-bottom: 10px;
}

.recall-description {
    font-size: 13px;

    line-height: 1.6;

    color: #63789d;
}

.recall-item {
    display: flex;

    gap: 10px;

    align-items: center;

    margin-top: 13px;
}

.recall-item-icon {
    width: 38px;
    height: 38px;

    border-radius: 50%;

    background: white;

    display: flex;

    align-items: center;

    justify-content: center;

    font-size: 17px;
}

.recall-item-title {
    color: #244b8a;

    font-size: 13px;

    font-weight: 800;
}

.recall-item-text {
    color: #7183a1;

    font-size: 11px;

    margin-top: 2px;
}


/* ============================================================
   ACCURACY TRAP
   ============================================================ */

.accuracy-trap {
    background:
        linear-gradient(
            110deg,
            #effcf9,
            #f4fffd
        );

    border: 1px solid #cdeee6;

    border-radius: 16px;

    padding: 18px 22px;

    margin-top: 8px;

    margin-bottom: 10px;
}

.accuracy-title {
    color: #08776b;

    font-size: 16px;

    font-weight: 800;
}

.accuracy-text {
    color: #66827f;

    font-size: 12px;

    margin-top: 4px;

    line-height: 1.6;
}


/* ============================================================
   FILE UPLOADER
   ============================================================ */

[data-testid="stFileUploader"] {
    background: white;

    border: 1px dashed #b9c8e5;

    border-radius: 16px;

    padding: 10px;
}


/* ============================================================
   BUTTONS
   ============================================================ */

.stButton > button {
    border-radius: 10px;

    border: 1px solid #dce4f3;

    background: white;

    color: #234679;

    font-weight: 700;
}

.stButton > button:hover {
    border-color: #6576e8;

    color: #3949cf;
}


/* ============================================================
   DATAFRAME
   ============================================================ */

[data-testid="stDataFrame"] {
    border-radius: 12px;
}


/* ============================================================
   FOOTER
   ============================================================ */

.footer {
    text-align: center;

    padding: 30px 0 5px;

    color: #8491a9;

    font-size: 11px;
}

</style>
"""))


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.html(dedent("""
    <div class="sidebar-brand">

        <div class="sidebar-shield">
            🛡️
        </div>

        <div class="sidebar-brand-name">
            FraudShield AI
        </div>

    </div>

    <div class="sidebar-tagline">
        Smarter Detection. Safer Tomorrow.
    </div>
    """))

    st.html(
        '<div class="sidebar-nav-title">Main Menu</div>'
    )

    page = st.radio(
        "Navigation",
        [
            "🏠  Overview",
            "📊  Model Performance",
            "🎚️  Threshold Analysis",
            "🔍  Fraud Prediction"
        ],
        label_visibility="collapsed"
    )

    st.html(
        '<div class="sidebar-nav-title">Model</div>'
    )

    if model_loaded:
        status = "● Model Loaded"
        status_color = "#079879"
    else:
        status = "● Model Error"
        status_color = "#d33d55"

    st.html(dedent(f"""
    <div class="sidebar-model-card">

        <div class="sidebar-model-title">
            Current Model
        </div>

        <div class="sidebar-model-name">
            🌲 Random Forest
        </div>

        <div class="sidebar-model-threshold">
            Decision Threshold: <b>0.30</b>
        </div>

        <div class="model-online"
             style="color:{status_color};">
            {status}
        </div>

    </div>
    """))


# ============================================================
# TOP BAR
# ============================================================

st.html(dedent("""
<div class="topbar">

    <div class="top-icon">
        ☼
    </div>

    <div class="profile">

        <div class="profile-circle">
            ●
        </div>

        FraudShield AI

    </div>

</div>
"""))


# ============================================================
# HERO
# ============================================================

st.html(dedent("""
<div class="hero">

    <div class="hero-content">

        <div class="hero-title">
            FraudShield <span>AI</span>
        </div>

        <div class="hero-subtitle">
            Advanced fraud detection for a safer digital world.
        </div>

        <div class="hero-description">
            Leveraging machine learning to identify fraudulent
            transactions and improve fraud detection through
            recall-focused decision optimization.
        </div>

    </div>

    <div class="hero-shield">
        🛡️
    </div>

    <div class="hero-feature feature-one">

        <div class="hero-feature-icon">
            💳
        </div>

        <div>
            Secure<br>Transactions
        </div>

    </div>

    <div class="hero-feature feature-two">

        <div class="hero-feature-icon">
            📈
        </div>

        <div>
            Better<br>Decisions
        </div>

    </div>

    <div class="hero-feature feature-three">

        <div class="hero-feature-icon">
            ✓
        </div>

        <div>
            Less<br>Fraud
        </div>

    </div>

</div>
"""))


# ============================================================
# OVERVIEW
# ============================================================

if page == "🏠  Overview":

    st.html(dedent("""
    <div class="page-heading">

        <div class="page-icon">
            🧠
        </div>

        <div class="page-title">
            Overview
        </div>

    </div>

    <div class="page-subtitle">
        Key insights into your fraud detection system and dataset.
    </div>
    """))


    # ========================================================
    # METRIC CARDS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.html(dedent("""
        <div class="metric-card">

            <div class="metric-top">

                <div class="metric-icon icon-green">
                    💳
                </div>

                <div class="metric-label">
                    Total Transactions
                </div>

            </div>

            <div class="metric-value">
                284,807
            </div>

            <div class="metric-description">
                Size of the dataset used for training and testing.
            </div>

        </div>
        """))


    with c2:

        st.html(dedent("""
        <div class="metric-card">

            <div class="metric-top">

                <div class="metric-icon icon-red">
                    ⚠️
                </div>

                <div class="metric-label">
                    Fraud Transactions
                </div>

            </div>

            <div class="metric-value">
                492
            </div>

            <div class="metric-description">
                Very small percentage, but high impact.
            </div>

        </div>
        """))


    with c3:

        st.html(dedent("""
        <div class="metric-card">

            <div class="metric-top">

                <div class="metric-icon icon-blue">
                    %
                </div>

                <div class="metric-label">
                    Fraud Rate
                </div>

            </div>

            <div class="metric-value">
                0.172%
            </div>

            <div class="metric-description">
                Only 0.172% of transactions are fraudulent.
            </div>

        </div>
        """))


    with c4:

        st.html(dedent("""
        <div class="metric-card">

            <div class="metric-top">

                <div class="metric-icon icon-purple">
                    🗄️
                </div>

                <div class="metric-label">
                    Features
                </div>

            </div>

            <div class="metric-value">
                30
            </div>

            <div class="metric-description">
                Time, V1–V28, Amount.
            </div>

        </div>
        """))


    st.markdown("<br>", unsafe_allow_html=True)


    # ========================================================
    # CHARTS
    # ========================================================

    chart1, chart2, recall = st.columns([1.25, 0.85, 1])


    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    with chart1:

        st.html(dedent("""
        <div class="card">

            <div class="card-title">
                📊 Class Distribution
            </div>

            <div class="card-subtitle">
                Normal vs Fraud Transactions
            </div>

        </div>
        """))

        fig, ax = plt.subplots(figsize=(7, 4))

        values = [284315, 492]
        labels = ["Normal", "Fraud"]

        bars = ax.bar(
            labels,
            values
        )

        ax.set_ylabel(
            "Number of Transactions"
        )

        ax.set_ylim(
            0,
            310000
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, value in zip(bars, values):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 6000,
                f"{value:,}",
                ha="center",
                fontweight="bold"
            )

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)


    # --------------------------------------------------------
    # CLASS IMBALANCE
    # --------------------------------------------------------

    with chart2:

        st.html(dedent("""
        <div class="card">

            <div class="card-title">
                ⚖️ Class Imbalance
            </div>

            <div class="card-subtitle">
                The dataset is highly imbalanced.
            </div>

        </div>
        """))

        fig, ax = plt.subplots(
            figsize=(5, 4)
        )

        ax.pie(
            [284315, 492],
            labels=["Normal", "Fraud"],
            autopct=lambda p:
                f"{p:.2f}%" if p > 1 else "",
            startangle=90
        )

        ax.set_title(
            "Transaction Distribution"
        )

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)


    # --------------------------------------------------------
    # WHY RECALL
    # --------------------------------------------------------

    with recall:

        st.html(dedent("""
        <div class="recall-card">

            <div class="recall-title">
                🎯 Why Recall Matters?
            </div>

            <div class="recall-description">
                In fraud detection, catching fraudulent transactions
                is crucial. FraudShield focuses on a stronger
                recall–precision trade-off.
            </div>

            <div class="recall-item">

                <div class="recall-item-icon">
                    🎯
                </div>

                <div>

                    <div class="recall-item-title">
                        Recall
                    </div>

                    <div class="recall-item-text">
                        Catch more fraudulent transactions.
                    </div>

                </div>

            </div>

            <div class="recall-item">

                <div class="recall-item-icon">
                    🛡️
                </div>

                <div>

                    <div class="recall-item-title">
                        Precision
                    </div>

                    <div class="recall-item-text">
                        Avoid excessive false alarms.
                    </div>

                </div>

            </div>

            <div class="recall-item">

                <div class="recall-item-icon">
                    📈
                </div>

                <div>

                    <div class="recall-item-title">
                        F1 Score
                    </div>

                    <div class="recall-item-text">
                        Balance precision and recall.
                    </div>

                </div>

            </div>

            <div class="recall-item">

                <div class="recall-item-icon">
                    📊
                </div>

                <div>

                    <div class="recall-item-title">
                        PR-AUC
                    </div>

                    <div class="recall-item-text">
                        Evaluate performance under severe
                        class imbalance.
                    </div>

                </div>

            </div>

        </div>
        """))


    # ========================================================
    # ACCURACY TRAP
    # ========================================================

    st.html(dedent("""
    <div class="accuracy-trap">

        <div class="accuracy-title">
            💡 The Accuracy Trap
        </div>

        <div class="accuracy-text">
            In highly imbalanced datasets, a model can achieve
            extremely high accuracy while still missing many
            fraudulent transactions.
        </div>

    </div>
    """))


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "📊  Model Performance":

    st.html(dedent("""
    <div class="page-heading">

        <div class="page-icon">
            📈
        </div>

        <div class="page-title">
            Model Performance
        </div>

    </div>

    <div class="page-subtitle">
        Before vs After performance on the same untouched test set.
    </div>
    """))


    # ========================================================
    # COMPARISON TABLE
    # ========================================================

    comparison = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "PR-AUC"
        ],

        "Before — Logistic Regression": [
            "99.918%",
            "84.62%",
            "61.97%",
            "71.54%",
            "72.38%"
        ],

        "After — Random Forest + 0.30": [
            "99.941%",
            "84.85%",
            "78.87%",
            "81.75%",
            "78.94%"
        ]
    })


    st.html(dedent("""
    <div class="card">

        <div class="card-title">
            🔄 Before vs After
        </div>

        <div class="card-subtitle">
            FraudShield improves recall while maintaining strong precision.
        </div>

    </div>
    """))


    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )


    st.markdown("<br>", unsafe_allow_html=True)


    # ========================================================
    # KEY METRICS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recall",
        "78.87%",
        "+16.90 pp"
    )

    c2.metric(
        "F1 Score",
        "81.75%",
        "+10.21 pp"
    )

    c3.metric(
        "PR-AUC",
        "78.94%",
        "+6.57 pp"
    )

    c4.metric(
        "False Negatives",
        "15",
        "12 fewer"
    )


    st.markdown("<br>", unsafe_allow_html=True)


    # ========================================================
    # CONFUSION MATRICES
    # ========================================================

    st.html(dedent("""
    <div class="page-heading">

        <div class="page-icon">
            🧩
        </div>

        <div class="page-title"
             style="font-size:24px;">
            Confusion Matrix Comparison
        </div>

    </div>
    """))


    col1, col2 = st.columns(2)


    # BEFORE

    with col1:

        st.html(dedent("""
        <div class="card">

            <div class="card-title">
                Before — Logistic Regression
            </div>

        </div>
        """))

        cm_before = np.array([
            [42480, 8],
            [27, 44]
        ])

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.heatmap(
            cm_before,
            annot=True,
            fmt="d",
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"],
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)


    # AFTER

    with col2:

        st.html(dedent("""
        <div class="card">

            <div class="card-title">
                After — Random Forest + 0.30
            </div>

        </div>
        """))

        cm_after = np.array([
            [42478, 10],
            [15, 56]
        ])

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        sns.heatmap(
            cm_after,
            annot=True,
            fmt="d",
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"],
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(
            fig,
            width="stretch"
        )

        plt.close(fig)


    # ========================================================
    # IMPACT
    # ========================================================

    st.html(dedent("""
    <div class="accuracy-trap">

        <div class="accuracy-title">
            🛡️ FraudShield Impact
        </div>

        <div class="accuracy-text">
            False negatives decreased from
            <b>27 → 15</b>, meaning the final solution
            caught <b>12 additional fraudulent transactions</b>
            on the test set.
        </div>

    </div>
    """))


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

elif page == "🎚️  Threshold Analysis":

    st.html(dedent("""
    <div class="page-heading">

        <div class="page-icon">
            🎚️
        </div>

        <div class="page-title">
            Threshold Analysis
        </div>

    </div>

    <div class="page-subtitle">
        Understanding the trade-off between catching fraud and
        generating false alarms.
    </div>
    """))


    # ========================================================
    # THRESHOLD METRICS
    # ========================================================

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Threshold",
        "0.30"
    )

    c2.metric(
        "Validation Recall",
        "80.28%"
    )

    c3.metric(
        "Validation Precision",
        "91.94%"
    )


    st.markdown("<br>", unsafe_allow_html=True)


    # ========================================================
    # THRESHOLD TABLE
    # ========================================================

    threshold_data = pd.DataFrame({

        "Threshold": [
            0.50,
            0.45,
            0.40,
            0.35,
            0.30,
            0.25,
            0.20,
            0.15,
            0.10,
            0.05
        ],

        "Precision (%)": [
            98.25,
            98.25,
            96.55,
            94.92,
            91.94,
            90.48,
            89.06,
            87.69,
            79.45,
            56.31
        ],

        "Recall (%)": [
            78.87,
            78.87,
            78.87,
            78.87,
            80.28,
            80.28,
            80.28,
            80.28,
            81.69,
            81.69
        ],

        "F1 Score (%)": [
            87.50,
            87.50,
            86.82,
            86.15,
            85.71,
            85.07,
            84.44,
            83.82,
            80.56,
            66.67
        ]
    })


    st.html(dedent("""
    <div class="card">

        <div class="card-title">
            🎚️ Threshold Comparison
        </div>

        <div class="card-subtitle">
            Lower thresholds can catch more fraud but may increase
            false positives.
        </div>

    </div>
    """))


    st.dataframe(
        threshold_data,
        width="stretch",
        hide_index=True
    )


    st.markdown("<br>", unsafe_allow_html=True)


    # ========================================================
    # PRECISION RECALL GRAPH
    # ========================================================

    st.html(dedent("""
    <div class="card">

        <div class="card-title">
            📈 Precision vs Recall
        </div>

        <div class="card-subtitle">
            The decision threshold controls the balance between
            fraud detection and false alarms.
        </div>

    </div>
    """))


    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        threshold_data["Threshold"],
        threshold_data["Precision (%)"],
        marker="o",
        label="Precision"
    )

    ax.plot(
        threshold_data["Threshold"],
        threshold_data["Recall (%)"],
        marker="o",
        label="Recall"
    )

    ax.axvline(
        0.30,
        linestyle="--",
        label="Selected Threshold = 0.30"
    )

    ax.set_xlabel(
        "Decision Threshold"
    )

    ax.set_ylabel(
        "Percentage"
    )

    ax.set_title(
        "Precision–Recall Trade-off"
    )

    ax.legend()

    ax.grid(
        alpha=0.2
    )

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


    # ========================================================
    # WHY 0.30
    # ========================================================

    st.html(dedent("""
    <div class="accuracy-trap">

        <div class="accuracy-title">
            🎯 Why did we choose 0.30?
        </div>

        <div class="accuracy-text">
            During validation, 0.30 provided a stronger
            recall–precision trade-off. The selected model
            was then evaluated on the untouched test set
            to measure final performance.
        </div>

    </div>
    """))


# ============================================================
# FRAUD PREDICTION
# ============================================================

elif page == "🔍  Fraud Prediction":

    st.html(dedent("""
    <div class="page-heading">

        <div class="page-icon">
            🔍
        </div>

        <div class="page-title">
            Fraud Prediction
        </div>

    </div>

    <div class="page-subtitle">
        Upload transaction data and let FraudShield AI analyze it.
    </div>
    """))


    # ========================================================
    # MODEL CHECK
    # ========================================================

    if not model_loaded:

        st.error(
            "Model could not be loaded. "
            "Please make sure model.pkl is inside the "
            "FraudShield-AI folder."
        )

    else:

        # ====================================================
        # UPLOAD CARD
        # ====================================================

        st.html(dedent("""
        <div class="card">

            <div class="card-title">
                📂 Upload Transaction Data
            </div>

            <div class="card-subtitle">
                Upload a CSV containing the transaction features
                required by the trained model.
            </div>

            <div style="
                margin-top:12px;
                color:#244b87;
                font-size:13px;
                font-weight:700;">
                Expected features
            </div>

            <div style="
                margin-top:6px;
                color:#7183a1;
                font-size:12px;">
                Time &nbsp; • &nbsp; V1–V28 &nbsp; • &nbsp; Amount
            </div>

            <div style="
                margin-top:6px;
                color:#8794aa;
                font-size:11px;">
                The Class column is not required.
                FraudShield generates the prediction automatically.
            </div>

        </div>
        """))


        uploaded_file = st.file_uploader(
            "Choose a transaction CSV",
            type=["csv"]
        )


        # ====================================================
        # PROCESS FILE
        # ====================================================

        if uploaded_file is not None:

            try:

                data = pd.read_csv(
                    uploaded_file
                )


                # ============================================
                # CHECK REQUIRED COLUMNS
                # ============================================

                missing_columns = [
                    col
                    for col in REQUIRED_COLUMNS
                    if col not in data.columns
                ]


                if missing_columns:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )


                else:

                    # ========================================
                    # INPUT FEATURES
                    # ========================================

                    X_input = data[
                        REQUIRED_COLUMNS
                    ]


                    # ========================================
                    # PREDICTION
                    # ========================================

                    probabilities = model.predict_proba(
                        X_input
                    )[:, 1]


                    predictions = (
                        probabilities >= THRESHOLD
                    ).astype(int)


                    # ========================================
                    # RESULTS TABLE
                    # ========================================

                    results = pd.DataFrame({

                        "Transaction":
                            range(
                                1,
                                len(data) + 1
                            ),

                        "Fraud Probability (%)":
                            (
                                probabilities * 100
                            ).round(2),

                        "Prediction": [

                            "🚨 FRAUD"
                            if p == 1
                            else "✅ NORMAL"

                            for p in predictions
                        ]
                    })


                    st.html(dedent("""
                    <div class="page-heading"
                         style="margin-top:25px;">

                        <div class="page-icon">
                            📋
                        </div>

                        <div class="page-title"
                             style="font-size:24px;">
                            Prediction Results
                        </div>

                    </div>
                    """))


                    st.dataframe(
                        results,
                        width="stretch",
                        hide_index=True
                    )


                    # ========================================
                    # SUMMARY
                    # ========================================

                    fraud_count = int(
                        predictions.sum()
                    )

                    normal_count = (
                        len(predictions)
                        - fraud_count
                    )


                    st.markdown(
                        "<br>",
                        unsafe_allow_html=True
                    )


                    c1, c2, c3 = st.columns(3)


                    c1.metric(
                        "Transactions Analyzed",
                        len(data)
                    )


                    c2.metric(
                        "Normal",
                        normal_count
                    )


                    c3.metric(
                        "Fraud Detected",
                        fraud_count
                    )


                    st.markdown(
                        "<br>",
                        unsafe_allow_html=True
                    )


                    # ========================================
                    # FINAL RESULT
                    # ========================================

                    if fraud_count > 0:

                        st.html(dedent(f"""
                        <div style="
                            background:
                                linear-gradient(
                                    135deg,
                                    #fff0f3,
                                    #fff8f9
                                );

                            border:
                                2px solid #ffd0d8;

                            border-radius:20px;

                            padding:30px;

                            text-align:center;
                        ">

                            <div style="
                                font-size:52px;">
                                🚨
                            </div>

                            <div style="
                                color:#c73551;
                                font-size:30px;
                                font-weight:850;">
                                FRAUD DETECTED
                            </div>

                            <div style="
                                color:#71819d;
                                font-size:13px;
                                margin-top:7px;">
                                {fraud_count}
                                potentially fraudulent
                                transaction(s) detected.
                            </div>

                        </div>
                        """))


                    else:

                        st.html(dedent("""
                        <div style="
                            background:
                                linear-gradient(
                                    135deg,
                                    #edfff9,
                                    #f7fffc
                                );

                            border:
                                2px solid #c9eee3;

                            border-radius:20px;

                            padding:30px;

                            text-align:center;
                        ">

                            <div style="
                                font-size:52px;">
                                🛡️
                            </div>

                            <div style="
                                color:#138873;
                                font-size:30px;
                                font-weight:850;">
                                NO FRAUD DETECTED
                            </div>

                            <div style="
                                color:#71819d;
                                font-size:13px;
                                margin-top:7px;">
                                All analyzed transactions are
                                classified as normal by the
                                current model.
                            </div>

                        </div>
                        """))


                    st.markdown(
                        "<br>",
                        unsafe_allow_html=True
                    )


                    # ========================================
                    # THRESHOLD INFO
                    # ========================================

                    st.html(dedent(f"""
                    <div class="accuracy-trap">

                        <div class="accuracy-title">
                            🎚️ Decision Threshold: {THRESHOLD}
                        </div>

                        <div class="accuracy-text">
                            Transactions with a predicted fraud
                            probability greater than or equal to
                            <b>{THRESHOLD}</b> are classified as fraud.
                        </div>

                    </div>
                    """))


            except Exception as e:

                st.error(
                    f"Unable to process the uploaded file: {e}"
                )


# ============================================================
# FOOTER
# ============================================================

st.html(dedent("""
<div class="footer">

    🛡️ <b>FraudShield AI</b>

    &nbsp; | &nbsp;

    Nexus Hackathon 2026

    &nbsp; | &nbsp;

    Beyond Accuracy. Detect What Matters.

</div>
"""))