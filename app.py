import math
import heapq
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ==============================================================================
# PAGE CONFIG & DEEP NAVY / GOLD POLKA-DOT THEME
# ==============================================================================
st.set_page_config(
    page_title="Akhil's 7th Sense | Suncity Autonomous Spatial Navigation",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Deep Navy & Gold Polka-Dot Theme */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #070D19 !important;
        background-image:
            radial-gradient(rgba(250, 204, 21, 0.24) 1.5px, transparent 1.5px),
            radial-gradient(rgba(212, 175, 55, 0.13) 1.1px, #070D19 1.1px);
        background-size: 32px 32px;
        background-position: 0 0, 16px 16px;
        color: #F8FAFC !important;
    }
    [data-testid="stHeader"] {
        background-image: none !important;
        background-color: rgba(7, 13, 25, 0.88) !important;
    }
    p, span, label, div, li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: #F1F5F9 !important;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
        color: #FACC15 !important;
        font-weight: 800 !important;
    }
    button[data-baseweb="tab"] p {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FACC15 !important;
        font-weight: 800 !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B1324;
        border-right: 1px solid rgba(250, 204, 21, 0.32);
    }

    /* Welcome to Suncity Splash Portal */
    .welcome-portal {
        background: radial-gradient(circle at 50% 25%, rgba(30, 58, 138, 0.72) 0%, rgba(11, 19, 36, 0.96) 68%, rgba(7, 13, 25, 0.99) 100%);
        border: 1.5px solid rgba(250, 204, 21, 0.65);
        border-radius: 22px;
        padding: 46px 34px 36px 34px;
        margin: 18px auto 18px auto;
        max-width: 960px;
        text-align: center;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.68), 0 0 40px rgba(250, 204, 21, 0.12);
    }
    .welcome-kicker {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        background: rgba(250, 204, 21, 0.14);
        border: 1px solid rgba(250, 204, 21, 0.45);
        color: #FACC15 !important;
        margin-bottom: 14px;
    }
    .welcome-headline {
        font-size: 3.0rem;
        font-weight: 900;
        letter-spacing: 0.6px;
        color: #F8FAFC !important;
        margin: 0 0 10px 0;
        line-height: 1.15;
    }
    .welcome-gold {
        color: #FACC15 !important;
    }
    .welcome-sub {
        font-size: 1.08rem;
        color: #CBD5E1 !important;
        max-width: 720px;
        margin: 0 auto 24px auto;
        line-height: 1.55;
    }
    .welcome-pills {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 10px;
    }
    .welcome-pill {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 10px;
        padding: 8px 14px;
        font-size: 0.85rem;
        color: #E2E8F0 !important;
    }

    /* Active City Cockpit Styles */
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(23, 37, 84, 0.94) 60%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(250, 204, 21, 0.50);
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 14px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.50);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC !important;
        letter-spacing: 0.4px;
        margin: 0;
    }
    .hero-gold {
        color: #FACC15 !important;
    }
    .hero-sub {
        color: #CBD5E1 !important;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .eta-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 58, 138, 0.88) 100%);
        border: 1px solid rgba(250, 204, 21, 0.55);
        border-left: 5px solid #FACC15;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .cockpit-card {
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(250, 204, 21, 0.35);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .hud-box {
        background: linear-gradient(180deg, rgba(11, 19, 36, 0.97) 0%, rgba(15, 23, 42, 0.97) 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-left: 5px solid #FACC15;
        border-radius: 12px;
        padding: 14px 18px;
    }
    .badge-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(250, 204, 21, 0.14);
        color: #FACC15 !important;
        border: 1px solid rgba(250, 204, 21, 0.35);
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .author-footer {
        margin-top: 28px;
        padding: 14px 20px;
        background: rgba(11, 19, 36, 0.94);
        border-top: 1px solid rgba(250, 204, 21, 0.40);
        border-radius: 10px;
        text-align: center;
        color: #CBD5E1 !important;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. SYNTHETIC TELEMETRY (100,000 RECORDS) & UNIFIED MULTI-NODE ML SUITE
# ==============================================================================
@st.cache_data(show_spinner=False)
def generate_telemetry_dataset(n_rows: int = 100000, seed: int = 42) -> pd.DataFrame:
    """Generates 100,000 multi-factor ADAS & Suncity traffic-flow telemetry records."""
    rng = np.random.default_rng(seed)
    weather = rng.choice(["Clear", "Rain", "Heavy Monsoon", "Fog"], size=n_rows, p=[0.46, 0.26, 0.16, 0.12])
    road_type = rng.choice(
        ["Outer Ring Arterial", "Radial Highway", "City Market Road", "Service Shortcut"],
        size=n_rows,
        p=[0.28, 0.30, 0.26, 0.16],
    )
    time_of_day = rng.choice(["Daylight", "Evening Peak", "Night"], size=n_rows, p=[0.44, 0.36, 0.20])

    speed_kmh = np.clip(rng.normal(48, 16, size=n_rows), 10, 105)
    visibility_m = np.where(
        weather == "Clear",
        rng.normal(450, 60, n_rows),
        np.where(
            weather == "Rain",
            rng.normal(220, 45, n_rows),
            np.where(weather == "Heavy Monsoon", rng.normal(95, 30, n_rows), rng.normal(75, 25, n_rows)),
        ),
    )
    visibility_m = np.clip(visibility_m, 20, 600)
    traffic_density = np.clip(rng.beta(2.2, 2.5, size=n_rows), 0.05, 0.99)
    pothole_index = np.where(
        road_type == "Service Shortcut",
        rng.uniform(0.45, 0.95, n_rows),
        np.where(road_type == "City Market Road", rng.uniform(0.25, 0.70, n_rows), rng.uniform(0.02, 0.30, n_rows)),
    )
    pedestrian_density = np.where(
        road_type == "City Market Road", rng.uniform(0.45, 0.95, n_rows), rng.uniform(0.05, 0.50, n_rows)
    )
    lane_width_m = np.where(
        road_type == "Outer Ring Arterial",
        rng.uniform(9.5, 12.0, n_rows),
        np.where(
            road_type == "Radial Highway",
            rng.uniform(8.0, 10.5, n_rows),
            np.where(road_type == "City Market Road", rng.uniform(6.0, 8.0, n_rows), rng.uniform(3.8, 5.5, n_rows)),
        ),
    )

    w_weather = np.select(
        [weather == "Heavy Monsoon", weather == "Fog", weather == "Rain"],
        [1.45, 1.35, 0.65],
        default=-0.45,
    )
    w_road = np.select(
        [road_type == "Service Shortcut", road_type == "City Market Road", road_type == "Radial Highway"],
        [0.85, 0.55, 0.10],
        default=-0.35,
    )
    w_time = np.select([time_of_day == "Night", time_of_day == "Evening Peak"], [0.65, 0.35], default=-0.20)

    logit = (
        -2.35
        + 0.032 * (speed_kmh - 45.0)
        - 0.0045 * (visibility_m - 250.0)
        + 1.65 * traffic_density
        + 1.80 * pothole_index
        + 1.35 * pedestrian_density
        - 0.14 * (lane_width_m - 7.0)
        + w_weather
        + w_road
        + w_time
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    high_risk = rng.binomial(1, prob)

    return pd.DataFrame({
        "weather": weather,
        "road_type": road_type,
        "time_of_day": time_of_day,
        "speed_kmh": np.round(speed_kmh, 1),
        "visibility_m": np.round(visibility_m, 1),
        "traffic_density": np.round(traffic_density, 3),
        "pothole_index": np.round(pothole_index, 3),
        "pedestrian_density": np.round(pedestrian_density, 3),
        "lane_width_m": np.round(lane_width_m, 2),
        "high_risk": high_risk,
    })


@st.cache_resource(show_spinner=False)
def train_7th_sense_models():
    """Trains a single unified multi-node scoring suite across 100k telemetry records."""
    df = generate_telemetry_dataset(n_rows=100000, seed=42)
    cat_cols = ["weather", "road_type", "time_of_day"]
    num_cols = ["speed_kmh", "visibility_m", "traffic_density", "pothole_index", "pedestrian_density", "lane_width_m"]

    X = df[cat_cols + num_cols]
    y = df["high_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Random Forest (120 Trees)": RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
        "Logistic Regression (XAI)": LogisticRegression(max_iter=500, random_state=42),
        "Decision Tree (CART)": DecisionTreeClassifier(max_depth=7, random_state=42),
        "Support Vector Machine (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    }

    trained = {}
    metrics_rows = []
    X_svm, _, y_svm, _ = train_test_split(X_train, y_train, train_size=12000, random_state=42, stratify=y_train)

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        if "Support Vector Machine" in name:
            pipe.fit(X_svm, y_svm)
        else:
            pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        trained[name] = pipe
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "Recall (Safety)": round(recall_score(y_test, preds), 4),
            "F1-Score": round(f1_score(y_test, preds), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        })

    return df, trained, pd.DataFrame(metrics_rows), num_cols, cat_cols


def explain_risk_xai(pipe: Pipeline, row_df: pd.DataFrame):
    """Computes exact log-odds feature contributions from the Logistic Regression pipeline."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    x_trans = prep.transform(row_df)
    if hasattr(x_trans, "toarray"):
        x_trans = x_trans.toarray()
    x_vec = x_trans[0]
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    feature_names = prep.get_feature_names_out()

    contribs = []
    for fname, val, w in zip(feature_names, x_vec, coefs):
        clean_name = fname.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        contrib = float(val * w)
        if abs(contrib) > 0.01:
            contribs.append({"Feature": clean_name, "LogOdds_Impact": round(contrib, 3)})

    contrib_df = pd.DataFrame(contribs).sort_values("LogOdds_Impact", key=abs, ascending=False)
    prob = float(pipe.predict_proba(row_df)[0, 1])
    return prob, intercept, contrib_df


# ==============================================================================
# 2. SUNCITY (10 SQ KM) SPATIAL GRAPH, FLOW-TO-SPEED ETA & TOP-3 ROUTER
# ==============================================================================
# 10 sq km city on a 3.162 km x 3.162 km plane (19 junctions, 34 bidirectional corridors, 3 congestion zones)
SUNCITY_NODES = {
    "N1": {"name": "North Horizon Gate", "x": 1.58, "y": 3.05, "zone": "Highway Gateway", "signal_s": 15},
    "N2": {"name": "NE Solar Industrial Ring", "x": 2.75, "y": 2.65, "zone": "Outer Ring", "signal_s": 10},
    "N3": {"name": "East Harbor Freight Hub", "x": 3.05, "y": 1.58, "zone": "Logistics Hub", "signal_s": 18},
    "N4": {"name": "SE Logistics Terminal", "x": 2.72, "y": 0.52, "zone": "Outer Ring", "signal_s": 12},
    "N5": {"name": "South Beacon Gate", "x": 1.58, "y": 0.15, "zone": "Highway Gateway", "signal_s": 20},
    "N6": {"name": "SW Garden Residential Ring", "x": 0.45, "y": 0.55, "zone": "Outer Ring", "signal_s": 10},
    "N7": {"name": "West Innovation Corridor", "x": 0.14, "y": 1.58, "zone": "IT & Commercial", "signal_s": 18},
    "N8": {"name": "NW Biotech & Aero Ring", "x": 0.46, "y": 2.62, "zone": "Outer Ring", "signal_s": 10},
    # Mid-Ring Arterial Connectors
    "M1": {"name": "NE Logistics Interchange", "x": 2.25, "y": 2.38, "zone": "Mid-Ring Arterial", "signal_s": 22},
    "M2": {"name": "SE Cold-Chain Junction", "x": 2.28, "y": 0.82, "zone": "Mid-Ring Arterial", "signal_s": 24},
    "M3": {"name": "SW Sunbeam Metro Plaza", "x": 0.85, "y": 0.82, "zone": "Congestion Zone", "signal_s": 34},
    "M4": {"name": "NW Tech Park Flyover", "x": 0.86, "y": 2.34, "zone": "Mid-Ring Arterial", "signal_s": 20},
    # Inner Ring & Major Traffic Circles
    "C1": {"name": "North Solstice Circle", "x": 1.58, "y": 2.28, "zone": "Inner Ring", "signal_s": 28},
    "C2": {"name": "East Meridian Cross", "x": 2.28, "y": 1.58, "zone": "Congestion Zone", "signal_s": 36},
    "C3": {"name": "South Marina Underpass", "x": 1.58, "y": 0.88, "zone": "Inner Ring", "signal_s": 30},
    "C4": {"name": "West Sundial Circle", "x": 0.88, "y": 1.58, "zone": "Congestion Zone", "signal_s": 40},
    # Central Core & Bazaar Shortcuts
    "H0": {"name": "Suncity Central Plaza", "x": 1.58, "y": 1.58, "zone": "Central Congestion Core", "signal_s": 48},
    "S1": {"name": "Old Bazaar Lane", "x": 1.22, "y": 1.95, "zone": "Bazaar Shortcut", "signal_s": 22},
    "S2": {"name": "Canal Service Cut", "x": 1.96, "y": 1.18, "zone": "Service Lane", "signal_s": 18},
}

CONGESTION_ZONES = [
    {
        "name": "Central Plaza & Bazaar Congestion Zone",
        "x0": 1.05, "y0": 1.15, "x1": 2.12, "y1": 2.08,
        "fill": "rgba(239, 68, 68, 0.10)",
        "border": "rgba(239, 68, 68, 0.45)",
    },
    {
        "name": "West Innovation & Sundial Peak Bottleneck Zone",
        "x0": 0.58, "y0": 0.68, "x1": 1.12, "y1": 1.82,
        "fill": "rgba(245, 158, 11, 0.10)",
        "border": "rgba(245, 158, 11, 0.45)",
    },
    {
        "name": "East Harbor & Meridian Freight Interchange Zone",
        "x0": 2.08, "y0": 1.25, "x1": 2.85, "y1": 2.05,
        "fill": "rgba(56, 189, 248, 0.08)",
        "border": "rgba(56, 189, 248, 0.40)",
    },
]

# Tuple format: (u, v, road_name, rtype, width_m, speed_lim, capacity_vph, potholes, bumps, base_traffic, ped)
SUNCITY_EDGES = [
    # Outer Perimeter Ring (8 wide, high-capacity smooth arterials)
    ("N1", "N2", "North-East Solar Ring", "Outer Ring Arterial", 11.0, 65, 2200, 1, 1, 0.18, 0.08),
    ("N2", "N3", "East Harbor Ringway", "Outer Ring Arterial", 11.5, 65, 2200, 0, 1, 0.22, 0.06),
    ("N3", "N4", "South-East Freight Ring", "Outer Ring Arterial", 11.5, 65, 2200, 1, 1, 0.20, 0.07),
    ("N4", "N5", "South Perimeter Ring", "Outer Ring Arterial", 11.0, 60, 2000, 1, 2, 0.25, 0.12),
    ("N5", "N6", "South-West Garden Ring", "Outer Ring Arterial", 11.0, 65, 2200, 1, 1, 0.18, 0.10),
    ("N6", "N7", "West Innovation Ringway", "Outer Ring Arterial", 11.0, 60, 2000, 0, 1, 0.28, 0.14),
    ("N7", "N8", "North-West Solar Ring", "Outer Ring Arterial", 11.0, 65, 2200, 1, 1, 0.16, 0.08),
    ("N8", "N1", "North Horizon Ringway", "Outer Ring Arterial", 11.0, 65, 2200, 0, 1, 0.18, 0.08),

    # Primary Radial Spokes (4 Outer Gateways to Inner Ring)
    ("N1", "C1", "North Horizon Radial", "Radial Highway", 9.5, 55, 1750, 1, 2, 0.35, 0.20),
    ("N3", "C2", "East Harbor Radial", "Radial Highway", 9.5, 55, 1750, 2, 2, 0.42, 0.22),
    ("N5", "C3", "South Beacon Radial", "Radial Highway", 9.0, 50, 1650, 2, 3, 0.48, 0.35),
    ("N7", "C4", "West Innovation Radial", "Radial Highway", 9.5, 55, 1750, 1, 2, 0.45, 0.25),

    # Diagonal Mid-Ring Express Connectors (8 bypass corridors)
    ("N2", "M1", "NE Industrial Spur", "Radial Highway", 9.5, 55, 1700, 1, 1, 0.26, 0.12),
    ("M1", "C1", "North Solstice Connector", "Radial Highway", 8.8, 48, 1550, 2, 2, 0.36, 0.22),
    ("M1", "C2", "East Logistics Bypass", "Radial Highway", 9.0, 50, 1600, 1, 2, 0.34, 0.20),
    ("N4", "M2", "SE Terminal Express", "Radial Highway", 9.5, 55, 1700, 1, 1, 0.24, 0.14),
    ("M2", "C2", "Meridian South Bypass", "Radial Highway", 8.8, 48, 1550, 2, 2, 0.38, 0.25),
    ("M2", "C3", "South Cold-Chain Link", "Radial Highway", 8.8, 48, 1550, 2, 2, 0.35, 0.24),
    ("N6", "M3", "SW Metro Arterial", "Radial Highway", 8.5, 45, 1500, 2, 3, 0.56, 0.42),
    ("M3", "C3", "Marina West Connector", "City Market Road", 7.8, 40, 1300, 3, 3, 0.58, 0.45),
    ("M3", "C4", "Sunbeam Metro Feeder", "City Market Road", 7.6, 38, 1250, 3, 4, 0.64, 0.52),
    ("N8", "M4", "NW Biotech Flyover", "Radial Highway", 9.5, 55, 1700, 1, 1, 0.25, 0.12),
    ("M4", "C4", "Tech Park North Link", "Radial Highway", 8.8, 48, 1550, 2, 2, 0.42, 0.26),
    ("M4", "C1", "Solstice North Bypass", "Radial Highway", 8.8, 48, 1550, 1, 2, 0.34, 0.20),

    # Inner Solstice Ring (4 segments)
    ("C1", "C2", "NE Solstice Boulevard", "Radial Highway", 8.5, 45, 1500, 2, 3, 0.48, 0.35),
    ("C2", "C3", "SE Solstice Boulevard", "Radial Highway", 8.5, 45, 1500, 2, 3, 0.44, 0.30),
    ("C3", "C4", "SW Solstice Boulevard", "Radial Highway", 8.5, 45, 1500, 3, 3, 0.54, 0.40),
    ("C4", "C1", "NW Solstice Boulevard", "Radial Highway", 8.5, 45, 1500, 2, 3, 0.50, 0.38),

    # Central Plaza Cross-Spokes (4 high-congestion market avenues)
    ("C1", "H0", "North Plaza Avenue", "City Market Road", 7.2, 35, 1150, 2, 4, 0.68, 0.70),
    ("C2", "H0", "East Plaza Avenue", "City Market Road", 7.2, 35, 1150, 3, 4, 0.70, 0.72),
    ("C3", "H0", "South Marina Underpass", "City Market Road", 7.0, 35, 1150, 3, 4, 0.65, 0.64),
    ("C4", "H0", "West Plaza Avenue", "City Market Road", 7.2, 35, 1150, 2, 4, 0.72, 0.75),

    # Narrow Shortcuts / Service Lanes (6 pothole-heavy shortcuts)
    ("C4", "S1", "West Bazaar Entry", "Service Shortcut", 4.6, 28, 750, 6, 5, 0.60, 0.78),
    ("S1", "C1", "Old Bazaar Lane", "Service Shortcut", 4.4, 25, 700, 8, 6, 0.66, 0.85),
    ("S1", "H0", "Plaza Back Alley", "Service Shortcut", 4.2, 22, 650, 7, 5, 0.62, 0.80),
    ("C2", "S2", "East Canal Cut", "Service Shortcut", 4.8, 30, 800, 5, 4, 0.48, 0.55),
    ("S2", "C3", "Canal Service Cut", "Service Shortcut", 4.6, 28, 750, 7, 5, 0.52, 0.60),
    ("S2", "H0", "South Plaza Service Cut", "Service Shortcut", 4.5, 25, 720, 6, 5, 0.56, 0.65),
]

VEHICLE_PROFILES = {
    "Lifesaver (Ambulance / Emergency)": {
        "icon": "🚑",
        "min_width_m": 5.0,
        "w_time": 3.5,
        "w_width": 0.15,
        "w_surface": 0.15,
        "w_risk": 0.55,
        "speed_mult": 1.25,
        "signal_mult": 0.20,
        "color": "#EF4444",
        "desc": "Minimum response ETA; uses emergency signal preemption and direct radial/plaza cuts while avoiding flooded underpasses.",
    },
    "Heavy Inter-City Trucker": {
        "icon": "🚛",
        "min_width_m": 8.5,
        "w_time": 1.0,
        "w_width": 3.0,
        "w_surface": 1.2,
        "w_risk": 1.6,
        "speed_mult": 0.85,
        "signal_mult": 1.15,
        "color": "#F59E0B",
        "desc": "Enforces >= 8.5 m arterial clearance; sweeps along Suncity's Outer Perimeter Ring & Mid-Ring Bypasses, avoiding inner congestion zones.",
    },
    "Quick-Commerce Two-Wheeler": {
        "icon": "🛵",
        "min_width_m": 3.5,
        "w_time": 1.5,
        "w_width": 0.1,
        "w_surface": 2.5,
        "w_risk": 2.6,
        "speed_mult": 1.0,
        "signal_mult": 0.85,
        "color": "#10B981",
        "desc": "Protects two-wheeler stability by penalizing potholes, waterlogging, and high-risk congestion zones while maintaining brisk ETAs.",
    },
    "Fragile Cargo / Cold-Chain Van": {
        "icon": "🚐",
        "min_width_m": 6.5,
        "w_time": 1.1,
        "w_width": 1.2,
        "w_surface": 3.4,
        "w_risk": 2.0,
        "speed_mult": 0.92,
        "signal_mult": 1.0,
        "color": "#38BDF8",
        "desc": "Minimizes vertical shock from potholes and speed bumps to protect sensitive medical/cold-chain payloads.",
    },
    "Autonomous Commuter EV (7th Sense)": {
        "icon": "🚘",
        "min_width_m": 5.5,
        "w_time": 1.6,
        "w_width": 0.8,
        "w_surface": 1.5,
        "w_risk": 2.3,
        "speed_mult": 1.0,
        "signal_mult": 1.0,
        "color": "#A855F7",
        "desc": "Balanced multi-objective ADAS navigation weighing ETA, ride smoothness, flow-based speed, and real-time ML hazard probability.",
    },
}


def compute_flow_speed_kmh(speed_lim: float, traffic_ratio: float, speed_mult: float) -> float:
    """
    Greenshields / BPR-inspired parabolic flow-to-speed conversion:
    Degrades free-flow speed smoothly as traffic flow approaches corridor capacity,
    capped at vehicle-adjusted speed limit and floored at 8 km/h.
    """
    v_free = speed_lim * speed_mult
    v_eff = v_free * (1.0 - 0.62 * (traffic_ratio ** 1.35))
    return max(8.0, min(v_free, v_eff))


def build_suncity_graph(
    ml_pipe: Pipeline,
    weather: str,
    time_of_day: str,
    flood_south: bool,
    gridlock_sundial: bool,
    pothole_old_bazaar: bool,
    plaza_congestion_surge: bool,
    dynamic_traffic_enabled: bool = True,
    sim_tick: int = 0,
):
    """Builds bidirectional Suncity road segments enriched with flow (veh/hr) & ML risk scores."""
    adj = {nid: [] for nid in SUNCITY_NODES}
    edge_records = []

    vis_map = {"Clear": 450.0, "Rain": 210.0, "Heavy Monsoon": 85.0, "Fog": 70.0}
    base_vis = vis_map[weather]

    batch_rows = []
    raw_edges = []

    for u, v, road_name, rtype, width_m, speed_lim, cap_vph, potholes, bumps, traffic, ped in SUNCITY_EDGES:
        n1, n2 = SUNCITY_NODES[u], SUNCITY_NODES[v]
        dist_km = math.hypot(n2["x"] - n1["x"], n2["y"] - n1["y"])

        eff_potholes = potholes + (9 if (pothole_old_bazaar and "Bazaar" in road_name) else 0)
        eff_traffic = traffic

        if dynamic_traffic_enabled and sim_tick > 0:
            edge_seed = sum(ord(ch) for ch in road_name)
            wave = 0.22 * math.sin(sim_tick * 0.85 + edge_seed * 0.37) + 0.14 * math.cos(sim_tick * 0.45 + edge_seed * 0.19)
            incident_spike = 0.0
            if rtype in ("City Market Road", "Radial Highway") and ((sim_tick + edge_seed) % 7 == 0):
                incident_spike = 0.28
            eff_traffic = float(np.clip(eff_traffic + wave + incident_spike, 0.06, 0.98))

        if gridlock_sundial and (u in ("C4", "M3") or v in ("C4", "M3")):
            eff_traffic = min(0.98, eff_traffic + 0.34)
        if plaza_congestion_surge and (u == "H0" or v == "H0"):
            eff_traffic = min(0.99, eff_traffic + 0.28)

        flooded = bool(flood_south and ("South" in road_name or u == "C3" or v == "C3") and rtype != "Outer Ring Arterial")
        flow_vph = int(round(eff_traffic * cap_vph))

        pothole_idx = min(0.98, eff_potholes / 12.0)
        batch_rows.append({
            "weather": weather,
            "road_type": rtype,
            "time_of_day": time_of_day,
            "speed_kmh": float(speed_lim),
            "visibility_m": base_vis,
            "traffic_density": eff_traffic,
            "pothole_index": pothole_idx,
            "pedestrian_density": ped,
            "lane_width_m": width_m,
        })
        raw_edges.append({
            "u": u,
            "v": v,
            "road_name": road_name,
            "road_type": rtype,
            "dist_km": dist_km,
            "width_m": width_m,
            "speed_lim": speed_lim,
            "cap_vph": cap_vph,
            "flow_vph": flow_vph,
            "potholes": eff_potholes,
            "bumps": bumps,
            "traffic": eff_traffic,
            "ped": ped,
            "flooded": flooded,
        })

    probs = ml_pipe.predict_proba(pd.DataFrame(batch_rows))[:, 1]

    for edge, risk_p in zip(raw_edges, probs):
        edge["ml_risk"] = float(min(0.99, risk_p + (0.25 if edge["flooded"] else 0.0)))
        edge_records.append(edge)

        for a, b in [(edge["u"], edge["v"]), (edge["v"], edge["u"])]:
            e_dir = dict(edge)
            e_dir["from"] = a
            e_dir["to"] = b
            adj[a].append(e_dir)

    return adj, edge_records


def solve_route_dijkstra(
    adj: dict,
    start: str,
    goal: str,
    profile: dict,
    naive_distance_only: bool = False,
    banned_edges: set = None,
):
    """Finds optimal path using flow-based ETA, surface smoothness, width clearance & ML risk."""
    if banned_edges is None:
        banned_edges = set()

    pq = [(0.0, start, [start], [])]
    best_cost = {start: 0.0}
    rejected_notes = {}

    while pq:
        cost, curr, path, edges_used = heapq.heappop(pq)
        if curr == goal:
            return path, edges_used, list(rejected_notes.values())

        if cost > best_cost.get(curr, float("inf")):
            continue

        for e in adj[curr]:
            nxt = e["to"]
            if nxt in path:
                continue
            if (curr, nxt) in banned_edges or (nxt, curr) in banned_edges:
                continue

            if naive_distance_only:
                step_cost = e["dist_km"]
            else:
                if e["flooded"]:
                    rejected_notes[e["road_name"]] = f"Blocked **{e['road_name']}**: Monsoon waterlogging / flood hazard."
                    continue
                if e["width_m"] < profile["min_width_m"]:
                    rejected_notes[e["road_name"]] = (
                        f"Excluded **{e['road_name']}** ({e['width_m']}m width < {profile['min_width_m']}m vehicle clearance)."
                    )
                    continue

                eff_speed = compute_flow_speed_kmh(e["speed_lim"], e["traffic"], profile["speed_mult"])
                sig_min = (SUNCITY_NODES[nxt]["signal_s"] * profile["signal_mult"]) / 60.0
                eta_min = (e["dist_km"] / eff_speed) * 60.0 + sig_min

                surface_pen = (e["potholes"] * 0.45 + e["bumps"] * 0.25)
                width_pen = max(0.0, (9.5 - e["width_m"]) * 0.45)
                risk_pen = e["ml_risk"] * 4.5

                step_cost = (
                    profile["w_time"] * eta_min
                    + profile["w_width"] * width_pen
                    + profile["w_surface"] * surface_pen
                    + profile["w_risk"] * risk_pen
                )

            new_cost = cost + step_cost
            if new_cost < best_cost.get(nxt, float("inf")):
                best_cost[nxt] = new_cost
                heapq.heappush(pq, (new_cost, nxt, path + [nxt], edges_used + [e]))

    return [], [], list(rejected_notes.values())


def get_top_k_routes(adj: dict, start: str, goal: str, profile: dict, k: int = 3):
    """Generates up to k distinct candidate routes (Yen-style edge penalization) for comparison."""
    candidates = []
    seen_paths = set()

    p1, e1, rej1 = solve_route_dijkstra(adj, start, goal, profile, naive_distance_only=False)
    if not p1:
        return [], rej1
    candidates.append((p1, e1))
    seen_paths.add(tuple(p1))

    # Generate alternative routes by banning one edge at a time from the primary path
    for idx in range(len(p1) - 1):
        ban = {(p1[idx], p1[idx + 1])}
        pk, ek, _ = solve_route_dijkstra(adj, start, goal, profile, naive_distance_only=False, banned_edges=ban)
        if pk and tuple(pk) not in seen_paths:
            seen_paths.add(tuple(pk))
            candidates.append((pk, ek))

    def score_cand(item):
        _, edges = item
        st_sum = summarize_route(edges, profile)
        return st_sum["eta_min"] + 0.05 * st_sum["avg_risk"] + 0.12 * st_sum["potholes"]

    best_primary = candidates[0]
    others = sorted(candidates[1:], key=score_cand)
    top_list = [best_primary] + others[: max(0, k - 1)]
    return top_list, rej1


def summarize_route(edges_used: list, profile: dict):
    if not edges_used:
        return {
            "dist_km": 0.0,
            "eta_min": 0.0,
            "avg_speed": 0.0,
            "avg_flow_vph": 0,
            "potholes": 0,
            "bumps": 0,
            "avg_risk": 0.0,
            "min_width": 0.0,
        }
    dist_km = sum(e["dist_km"] for e in edges_used)
    eta_min = 0.0
    speeds = []
    for e in edges_used:
        eff_speed = compute_flow_speed_kmh(e["speed_lim"], e["traffic"], profile["speed_mult"])
        speeds.append(eff_speed)
        sig_min = (SUNCITY_NODES[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
        eta_min += (e["dist_km"] / eff_speed) * 60.0 + sig_min
    potholes = sum(e["potholes"] for e in edges_used)
    bumps = sum(e["bumps"] for e in edges_used)
    avg_risk = float(np.mean([e["ml_risk"] for e in edges_used]))
    min_width = min(e["width_m"] for e in edges_used)
    avg_flow = int(round(np.mean([e["flow_vph"] for e in edges_used])))
    return {
        "dist_km": round(dist_km, 2),
        "eta_min": round(eta_min, 1),
        "avg_speed": round(float(np.mean(speeds)), 1),
        "avg_flow_vph": avg_flow,
        "potholes": potholes,
        "bumps": bumps,
        "avg_risk": round(avg_risk * 100, 1),
        "min_width": min_width,
    }


def compute_turn_instruction(path: list, step_idx: int):
    """Computes relative heading angle (LEFT / RIGHT / STRAIGHT / ARRIVED) for the HUD."""
    if len(path) < 2 or step_idx >= len(path) - 1:
        return "🏁 ARRIVED", "Destination Reached", 0, 0.0

    curr_id = path[step_idx]
    next_id = path[step_idx + 1]
    n_curr = SUNCITY_NODES[curr_id]
    n_next = SUNCITY_NODES[next_id]

    seg_dist_m = int(round(math.hypot(n_next["x"] - n_curr["x"], n_next["y"] - n_curr["y"]) * 1000))
    heading_deg = math.degrees(math.atan2(n_next["x"] - n_curr["x"], n_next["y"] - n_curr["y"]))

    if step_idx + 2 >= len(path):
        return "⬆️ STRAIGHT TO GOAL", f"Final approach to {n_next['name']}", seg_dist_m, heading_deg

    after_id = path[step_idx + 2]
    n_after = SUNCITY_NODES[after_id]
    v1x, v1y = n_next["x"] - n_curr["x"], n_next["y"] - n_curr["y"]
    v2x, v2y = n_after["x"] - n_next["x"], n_after["y"] - n_next["y"]

    ang1 = math.atan2(v1y, v1x)
    ang2 = math.atan2(v2y, v2x)
    diff = math.degrees(ang2 - ang1)
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360

    if diff > 24:
        turn_label = "⬅️ TURN LEFT"
    elif diff < -24:
        turn_label = "➡️ TURN RIGHT"
    else:
        turn_label = "⬆️ CONTINUE STRAIGHT"

    return turn_label, f"At {n_next['name']} toward {n_after['name']}", seg_dist_m, heading_deg


# ==============================================================================
# 3. PLOTLY VISUALIZATIONS (SUNCITY MAP + ROTATING HEADING-UP RADAR MINI-MAP)
# ==============================================================================
def render_suncity_map(
    edge_records: list,
    opt_path: list,
    naive_path: list,
    alt_paths: list,
    profile: dict,
    step_idx: int,
    show_congestion_zones: bool = True,
):
    fig = go.Figure()

    # 10 sq km boundary box (3.162 km x 3.162 km)
    fig.add_shape(
        type="rect", x0=0, y0=0, x1=3.162, y1=3.162,
        line=dict(color="rgba(250, 204, 21, 0.45)", width=1.8, dash="dot"),
        fillcolor="rgba(11, 19, 36, 0.55)",
    )

    # Shaded Traffic & Congestion Zones
    if show_congestion_zones:
        for cz in CONGESTION_ZONES:
            fig.add_shape(
                type="rect",
                x0=cz["x0"], y0=cz["y0"], x1=cz["x1"], y1=cz["y1"],
                line=dict(color=cz["border"], width=1.2, dash="dash"),
                fillcolor=cz["fill"],
            )
            short_zone = cz["name"].split(" Zone")[0].replace("Congestion ", "").replace("Bottleneck ", "").replace("Interchange ", "")
            fig.add_annotation(
                x=(cz["x0"] + cz["x1"]) / 2,
                y=cz["y0"] + 0.06,
                text=f"[{short_zone}]",
                showarrow=False,
                font=dict(size=8.5, color="#FDE68A"),
            )

    # Base road network colored by ML Risk & Traffic Flow
    for e in edge_records:
        n1, n2 = SUNCITY_NODES[e["u"]], SUNCITY_NODES[e["v"]]
        if e["flooded"]:
            col = "#3B82F6"
            w = 3.6
        elif e["ml_risk"] >= 0.65:
            col = "rgba(239, 68, 68, 0.58)"
            w = 2.6
        elif e["ml_risk"] >= 0.40:
            col = "rgba(245, 158, 11, 0.50)"
            w = 2.4
        else:
            col = "rgba(148, 163, 184, 0.34)"
            w = 2.2

        fig.add_trace(go.Scatter(
            x=[n1["x"], n2["x"]],
            y=[n1["y"], n2["y"]],
            mode="lines",
            line=dict(color=col, width=w),
            hoverinfo="text",
            text=(
                f"<b>{e['road_name']}</b> ({e['road_type']})<br>"
                f"Length: {e['dist_km']:.2f} km | Width: {e['width_m']} m<br>"
                f"Flow: {e['flow_vph']} / {e['cap_vph']} veh/hr ({int(e['traffic']*100)}%)<br>"
                f"Potholes: {e['potholes']} | Bumps: {e['bumps']} | ML Risk: {int(e['ml_risk']*100)}%"
            ),
            showlegend=False,
        ))

    # Secondary Candidate Route (#2) if distinct
    if len(alt_paths) >= 2:
        alt_p = alt_paths[1][0]
        if len(alt_p) >= 2:
            ax = [SUNCITY_NODES[nid]["x"] for nid in alt_p]
            ay = [SUNCITY_NODES[nid]["y"] for nid in alt_p]
            fig.add_trace(go.Scatter(
                x=ax, y=ay,
                mode="lines",
                name="Alt Route #2",
                line=dict(color="rgba(56, 189, 248, 0.60)", width=3.5, dash="dot"),
            ))

    # Naive shortest path
    if len(naive_path) >= 2:
        nx = [SUNCITY_NODES[nid]["x"] for nid in naive_path]
        ny = [SUNCITY_NODES[nid]["y"] for nid in naive_path]
        fig.add_trace(go.Scatter(
            x=nx, y=ny,
            mode="lines",
            name="Naive Shortest Path",
            line=dict(color="#94A3B8", width=2.8, dash="dash"),
        ))

    # Optimal 7th Sense route
    if len(opt_path) >= 2:
        ox = [SUNCITY_NODES[nid]["x"] for nid in opt_path]
        oy = [SUNCITY_NODES[nid]["y"] for nid in opt_path]
        fig.add_trace(go.Scatter(
            x=ox, y=oy,
            mode="lines+markers",
            name=f"7th Sense Best ({profile['icon']})",
            line=dict(color=profile["color"], width=6),
            marker=dict(size=8, color=profile["color"]),
        ))

    # Junction nodes
    node_x = [d["x"] for d in SUNCITY_NODES.values()]
    node_y = [d["y"] for d in SUNCITY_NODES.values()]
    node_labels = [f"{nid}: {d['name']} ({d['zone']})" for nid, d in SUNCITY_NODES.items()]
    node_colors = [
        "#38BDF8" if nid == opt_path[0] else ("#FACC15" if nid == opt_path[-1] else "#CBD5E1")
        for nid in SUNCITY_NODES
    ]
    node_sizes = [14 if nid in (opt_path[0], opt_path[-1]) else 9 for nid in SUNCITY_NODES]

    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=list(SUNCITY_NODES.keys()),
        textposition="top center",
        textfont=dict(color="#F8FAFC", size=10),
        hovertext=node_labels,
        hoverinfo="text",
        marker=dict(size=node_sizes, color=node_colors, line=dict(color="#0F172A", width=1.5)),
        name="Suncity Junctions (19)",
    ))

    # Active Vehicle Marker
    if opt_path:
        curr_nid = opt_path[min(step_idx, len(opt_path) - 1)]
        vx, vy = SUNCITY_NODES[curr_nid]["x"], SUNCITY_NODES[curr_nid]["y"]
        fig.add_trace(go.Scatter(
            x=[vx], y=[vy],
            mode="markers+text",
            text=[profile["icon"]],
            textfont=dict(size=20),
            marker=dict(size=24, color="rgba(250, 204, 21, 0.25)", line=dict(color="#FACC15", width=2)),
            name="Active Vehicle",
        ))

    fig.update_layout(
        title=dict(
            text="Suncity Autonomous Spatial Grid (10 km² • 19 Junctions • 34 Corridors)",
            font=dict(color="#F8FAFC", size=14),
            x=0.02,
            y=0.97,
        ),
        paper_bgcolor="#0B1324",
        plot_bgcolor="#070D19",
        height=520,
        margin=dict(l=45, r=20, t=78, b=40),
        xaxis=dict(range=[-0.15, 3.32], title="East–West (km)", gridcolor="rgba(148,163,184,0.16)", zeroline=False, color="#E2E8F0"),
        yaxis=dict(range=[-0.15, 3.32], title="North–South (km)", gridcolor="rgba(148,163,184,0.16)", zeroline=False, color="#E2E8F0", scaleanchor="x", scaleratio=1),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="rgba(250, 204, 21, 0.25)",
            borderwidth=1,
            font=dict(color="#F8FAFC", size=10.5),
        ),
    )
    return fig


def render_heading_up_minimap(edge_records: list, opt_path: list, profile: dict, step_idx: int, heading_deg: float):
    """Renders a zoomed, vehicle-centered radar mini-map rotated so vehicle heading points UP."""
    fig = go.Figure()
    if not opt_path:
        return fig

    curr_nid = opt_path[min(step_idx, len(opt_path) - 1)]
    cx, cy = SUNCITY_NODES[curr_nid]["x"], SUNCITY_NODES[curr_nid]["y"]
    theta = math.radians(heading_deg)

    def to_local(px, py):
        dx, dy = px - cx, py - cy
        rx = dx * math.cos(theta) - dy * math.sin(theta)
        ry = dx * math.sin(theta) + dy * math.cos(theta)
        return rx, ry

    for r in [0.4, 0.8]:
        ang = np.linspace(0, 2 * math.pi, 60)
        fig.add_trace(go.Scatter(
            x=r * np.cos(ang), y=r * np.sin(ang),
            mode="lines",
            line=dict(color="rgba(56, 189, 248, 0.22)", width=1, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    for e in edge_records:
        n1, n2 = SUNCITY_NODES[e["u"]], SUNCITY_NODES[e["v"]]
        x1, y1 = to_local(n1["x"], n1["y"])
        x2, y2 = to_local(n2["x"], n2["y"])
        fig.add_trace(go.Scatter(
            x=[x1, x2], y=[y1, y2],
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.35)", width=3),
            hoverinfo="skip", showlegend=False,
        ))

    rem_nodes = opt_path[min(step_idx, len(opt_path) - 1):]
    if len(rem_nodes) >= 2:
        pts = [to_local(SUNCITY_NODES[n]["x"], SUNCITY_NODES[n]["y"]) for n in rem_nodes]
        fig.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts],
            mode="lines+markers",
            line=dict(color=profile["color"], width=6),
            marker=dict(size=7, color="#FACC15"),
            hoverinfo="skip", showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[0], y=[0],
        mode="markers+text",
        text=["▲"],
        textfont=dict(size=18, color="#FACC15"),
        marker=dict(size=16, color="rgba(250, 204, 21, 0.25)", line=dict(color="#FACC15", width=2)),
        hoverinfo="skip", showlegend=False,
    ))

    fig.update_layout(
        title=dict(text="Heading-Up Radar Mini-Map (Zoomed Follow-Cam)", font=dict(color="#FACC15", size=12)),
        paper_bgcolor="rgba(11, 19, 36, 0.96)",
        plot_bgcolor="rgba(7, 13, 25, 0.98)",
        height=230,
        margin=dict(l=8, r=8, t=30, b=8),
        xaxis=dict(range=[-0.95, 0.95], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-0.75, 1.15], visible=False),
    )
    return fig


# ==============================================================================
# 4. SPLASH ENTRY SCREEN ("WELCOME TO SUNCITY") VS. ACTIVE CITY COCKPIT
# ==============================================================================
if "suncity_entered" not in st.session_state:
    st.session_state["suncity_entered"] = False

# Pre-warm cached ML models in background even on splash screen
df_telemetry, trained_models, metrics_df, num_cols, cat_cols = train_7th_sense_models()
xai_pipeline = trained_models["Logistic Regression (XAI)"]

if not st.session_state["suncity_entered"]:
    st.markdown(
        """
        <div class="welcome-portal">
            <div class="welcome-kicker">🛡️ Akhil's 7th Sense • Autonomous Spatial Intelligence</div>
            <div class="welcome-headline">Welcome to <span class="welcome-gold">Suncity</span></div>
            <div class="welcome-sub">
                A 10 km² smart urban mobility simulation combining real-time traffic-flow ETA prediction,
                multi-vehicle Dijkstra routing, 100,000-record supervised ML hazard scoring, and a cockpit HUD.
            </div>
            <div class="welcome-pills">
                <div class="welcome-pill">🗺️ <b>19 Junctions</b> &amp; 34 Corridors</div>
                <div class="welcome-pill">⏱️ <b>Live ETA</b> &amp; Flow-to-Speed Modeling</div>
                <div class="welcome-pill">🚑 <b>5 Vehicle Classes</b> &amp; Auto-Rerouting</div>
                <div class="welcome-pill">🤖 <b>5 ML Models</b> + XAI Attribution</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, btn_col, _ = st.columns([1.2, 1.3, 1.2])
    with btn_col:
        if st.button("☀️ Enter Suncity & Explore City Details →", use_container_width=True, type="primary"):
            st.session_state["suncity_entered"] = True
            st.rerun()

    st.markdown(
        """
        <div class="author-footer">
            🛡️ <b>Akhil's 7th Sense</b> — Built & Designed by <span style="color:#FACC15; font-weight:700;">Karanam Akhil</span> (Roll No.: <b>25LS4005</b>) •
            MBA (Logistics & Supply Chain Management), Gati Shakti Vishwavidyalaya
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ==============================================================================
# 5. MAIN SUNCITY APPLICATION LAYOUT (AFTER ENTERING SUNCITY)
# ==============================================================================
hdr_col1, hdr_col2 = st.columns([4.5, 1.0])
with hdr_col1:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">☀️ Akhil's <span class="hero-gold">7th Sense</span> — Suncity Autonomous Navigation &amp; ETA Cockpit</div>
            <div class="hero-sub">
                100,000 Telemetry Records • Unified Multi-Node ML Suite • Flow-Based ETA &amp; Top-3 Route Comparison • Dynamic Auto-Rerouting
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_col2:
    st.write("")
    if st.button("🏠 Welcome Screen", use_container_width=True):
        st.session_state["suncity_entered"] = False
        st.rerun()

with st.sidebar:
    st.markdown("### 🎛️ Vehicle & ML Scoring Engine")
    vehicle_choice = st.selectbox("Vehicle Class Profile", list(VEHICLE_PROFILES.keys()), index=0)
    profile = VEHICLE_PROFILES[vehicle_choice]
    st.caption(f"{profile['icon']} {profile['desc']}")

    active_scorer_name = st.selectbox(
        "Active ML Risk Scoring Model",
        list(trained_models.keys()),
        index=0,
    )
    active_scorer_pipe = trained_models[active_scorer_name]

    node_options = {f"{nid} — {d['name']}": nid for nid, d in SUNCITY_NODES.items()}
    origin_label = st.selectbox("Origin Node", list(node_options.keys()), index=6)  # N7 West Innovation Corridor
    dest_label = st.selectbox("Destination Node", list(node_options.keys()), index=2)  # N3 East Harbor Freight Hub
    origin_id = node_options[origin_label]
    dest_id = node_options[dest_label]

    dep_time_str = st.time_input("Departure Clock (for ETA)", value=datetime.now().time().replace(second=0, microsecond=0))

    st.markdown("---")
    st.markdown("### 🌦️ Traffic, Flow & Disruptions")
    env_weather = st.selectbox("Weather Condition", ["Clear", "Rain", "Heavy Monsoon", "Fog"], index=1)
    env_time = st.selectbox("Time of Day", ["Daylight", "Evening Peak", "Night"], index=1)

    dynamic_traffic = st.checkbox("📡 Dynamic Live Traffic & Auto-Rerouting", value=True)
    auto_stream_live = st.checkbox("⏱️ Auto-Stream Traffic Pulses (Every 3s)", value=False)
    show_zones = st.checkbox("🗺️ Show Congestion Zones on Map", value=True)
    plaza_congestion_surge = st.checkbox("🏙️ Central Plaza & Bazaar Surge", value=True)
    gridlock_sundial = st.checkbox("🚦 Peak Gridlock: Sundial & Metro (C4/M3)", value=True)
    pothole_old_bazaar = st.checkbox("🕳️ Pothole Cluster: Old Bazaar Lane", value=True)
    flood_south = st.checkbox("🌊 Monsoon Flood: South Marina Underpass", value=False)

tab_nav, tab_xai, tab_ml = st.tabs([
    "🧭 Suncity Autonomous Navigation, ETA & HUD",
    "🔍 Real-Time ADAS Telemetry & XAI Inspector",
    "📊 ML Benchmarking & 100k Telemetry Insights",
])

# ==============================================================================
# TAB 1: SUNCITY AUTONOMOUS NAVIGATION, LIVE ETA & COCKPIT HUD
# ==============================================================================
with tab_nav:
    if "traffic_tick" not in st.session_state:
        st.session_state["traffic_tick"] = 0
    if "reroute_events" not in st.session_state:
        st.session_state["reroute_events"] = []

    mission_sig = f"{origin_id}->{dest_id}:{vehicle_choice}"
    if st.session_state.get("mission_sig") != mission_sig:
        st.session_state["mission_sig"] = mission_sig
        st.session_state["current_node"] = origin_id
        st.session_state["completed_path"] = [origin_id]
        st.session_state["reroute_events"] = []
        st.session_state["last_planned_rem"] = None

    tbar1, tbar2, tbar3 = st.columns([1.2, 1.2, 2.2])
    if tbar1.button("🔄 Pulse Live Traffic Update", use_container_width=True):
        st.session_state["traffic_tick"] += 1
        st.rerun()
    if tbar2.button("🏁 Restart Mission at Origin", use_container_width=True):
        st.session_state["current_node"] = origin_id
        st.session_state["completed_path"] = [origin_id]
        st.session_state["reroute_events"] = []
        st.session_state["last_planned_rem"] = None
        st.rerun()
    tbar3.caption(
        f"📡 Suncity Telemetry Pulse #{st.session_state['traffic_tick']} • "
        f"{'Dynamic Auto-Rerouting ACTIVE' if dynamic_traffic else 'Static Traffic Mode'}"
    )

    adj, edge_records = build_suncity_graph(
        active_scorer_pipe,
        env_weather,
        env_time,
        flood_south,
        gridlock_sundial,
        pothole_old_bazaar,
        plaza_congestion_surge,
        dynamic_traffic_enabled=dynamic_traffic,
        sim_tick=st.session_state["traffic_tick"],
    )

    if origin_id == dest_id:
        st.warning("Origin and Destination are identical. Please pick two different Suncity junctions in the sidebar.")
    else:
        curr_node = st.session_state.get("current_node", origin_id)
        if curr_node not in SUNCITY_NODES:
            curr_node = origin_id
            st.session_state["current_node"] = origin_id

        top_candidates, rejected_reasons = get_top_k_routes(adj, curr_node, dest_id, profile, k=3)
        naive_path, naive_edges, _ = solve_route_dijkstra(adj, origin_id, dest_id, profile, naive_distance_only=True)

        if not top_candidates:
            st.error("No feasible route found from current position under active flood/width constraints.")
        else:
            rem_path, rem_edges = top_candidates[0]

            prev_rem = st.session_state.get("last_planned_rem")
            if prev_rem is not None and len(prev_rem) > 1 and prev_rem[0] == curr_node and prev_rem != rem_path:
                old_names = " → ".join([SUNCITY_NODES[n]["name"] for n in prev_rem])
                new_names = " → ".join([SUNCITY_NODES[n]["name"] for n in rem_path])
                st.session_state["reroute_events"].insert(
                    0,
                    f"Pulse #{st.session_state['traffic_tick']} at **{SUNCITY_NODES[curr_node]['name']}**: "
                    f"Rerouted automatically to `{new_names}` (replaced `{old_names}`).",
                )
            st.session_state["last_planned_rem"] = list(rem_path)

            if st.session_state["reroute_events"]:
                st.info("⚡ **Autonomous Reroute Triggered:** " + st.session_state["reroute_events"][0])

            completed_prefix = st.session_state.get("completed_path", [origin_id])
            if completed_prefix[-1] == curr_node:
                opt_path = completed_prefix[:-1] + rem_path
            else:
                opt_path = rem_path

            opt_edges = []
            for a, b in zip(opt_path[:-1], opt_path[1:]):
                match_e = next((e for e in adj[a] if e["to"] == b), None)
                if match_e:
                    opt_edges.append(match_e)

            st.session_state["step_idx"] = max(0, len(opt_path) - len(rem_path))

            opt_stats = summarize_route(opt_edges, profile)
            rem_stats = summarize_route(rem_edges, profile)
            naive_stats = summarize_route(naive_edges, profile)

            # Calculate Arrival Clock Time from Departure Clock + Total Trip ETA
            dep_dt = datetime.combine(datetime.today(), dep_time_str)
            arr_dt = dep_dt + timedelta(minutes=opt_stats["eta_min"])
            arr_clock_str = arr_dt.strftime("%I:%M %p")
            eta_delta = round(opt_stats["eta_min"] - naive_stats["eta_min"], 1)

            # Prominent Estimated Time of Arrival (ETA) Banner
            st.markdown(
                f"""
                <div class="eta-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                        <div>
                            <div style="font-size:0.78rem; color:#FDE68A; text-transform:uppercase; letter-spacing:1.1px; font-weight:700;">
                                ⏱️ Suncity Live Estimated Time of Arrival (ETA)
                            </div>
                            <div style="font-size:1.85rem; font-weight:900; color:#FACC15;">
                                {opt_stats['eta_min']} min total &nbsp;•&nbsp; Arriving at <span style="color:#38BDF8;">{arr_clock_str}</span>
                            </div>
                        </div>
                        <div style="text-align:right; font-size:0.88rem; color:#E2E8F0;">
                            <div><b>Remaining Trip ETA:</b> {rem_stats['eta_min']} min ({rem_stats['dist_km']} km left)</div>
                            <div><b>Avg Flow Speed:</b> {opt_stats['avg_speed']} km/h • <b>Avg Flow:</b> {opt_stats['avg_flow_vph']} veh/hr</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Estimated Arrival", arr_clock_str, f"{opt_stats['eta_min']} min ({eta_delta:+.1f}m vs shortest)")
            k2.metric("Route Distance", f"{opt_stats['dist_km']} km", f"{round(opt_stats['dist_km'] - naive_stats['dist_km'], 2):+.2f} km vs shortest")
            k3.metric("Potholes / Bumps", f"{opt_stats['potholes']} / {opt_stats['bumps']}", f"{opt_stats['potholes'] - naive_stats['potholes']:+d} potholes")
            k4.metric("Avg ML Hazard Risk", f"{opt_stats['avg_risk']}%", f"{round(opt_stats['avg_risk'] - naive_stats['avg_risk'], 1):+.1f}% vs shortest")
            k5.metric("Min Lane Width", f"{opt_stats['min_width']} m", f"Req: >= {profile['min_width_m']} m")

            col_map, col_xai_side = st.columns([2.25, 1.0])
            with col_map:
                st.plotly_chart(
                    render_suncity_map(
                        edge_records, opt_path, naive_path, top_candidates, profile, st.session_state["step_idx"], show_zones
                    ),
                    use_container_width=True,
                )

            with col_xai_side:
                st.markdown("#### 🧠 XAI Route Decision Log")
                st.markdown(
                    f"""
                    <div class="cockpit-card">
                        <span class="badge-pill">{profile['icon']} {vehicle_choice.split('(')[0].strip()}</span>
                        <span class="badge-pill">🤖 {active_scorer_name.split('(')[0].strip()}</span>
                        <span class="badge-pill">{len(opt_edges)} Segments</span>
                        <p style="margin-top:8px; font-size:0.88rem; color:#CBD5E1;">
                            <b>Chosen Corridor:</b><br>{' → '.join([SUNCITY_NODES[n]['name'] for n in opt_path])}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.session_state.get("reroute_events"):
                    st.markdown("**⚡ Live Autonomous Reroute History:**")
                    for ev in st.session_state["reroute_events"][:3]:
                        st.markdown(f"- {ev}")
                if rejected_reasons:
                    st.markdown("**Why Alternative Shortcuts Were Rejected:**")
                    for reason in rejected_reasons[:5]:
                        st.markdown(f"- {reason}")
                elif not st.session_state.get("reroute_events"):
                    st.success("All primary corridors clear; optimal path selected on flow-adjusted ETA + smoothness + ML safety.")

            # Top-3 Candidate Route Comparison Table
            if len(top_candidates) > 1:
                with st.expander("🛣️ Top Candidate Routes from Current Position (ETA & Flow Comparison)", expanded=True):
                    cand_rows = []
                    labels = ["Option 1 (7th Sense Optimal)", "Option 2 (Alternate Bypass)", "Option 3 (Secondary Corridor)"]
                    for idx_c, (c_path, c_edges) in enumerate(top_candidates):
                        c_sum = summarize_route(c_edges, profile)
                        c_arr = (dep_dt + timedelta(minutes=c_sum["eta_min"])).strftime("%I:%M %p")
                        cand_rows.append({
                            "Rank": labels[idx_c] if idx_c < len(labels) else f"Option {idx_c + 1}",
                            "Path": " → ".join([SUNCITY_NODES[n]["name"] for n in c_path]),
                            "Rem. ETA (min)": c_sum["eta_min"],
                            "Est. Arrival": c_arr,
                            "Dist (km)": c_sum["dist_km"],
                            "Avg Speed (km/h)": c_sum["avg_speed"],
                            "Potholes": c_sum["potholes"],
                            "ML Risk (%)": c_sum["avg_risk"],
                        })
                    st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)

            st.markdown("---")
            turn_cmd, turn_sub, next_dist_m, heading_deg = compute_turn_instruction(opt_path, st.session_state["step_idx"])
            curr_edge = opt_edges[min(st.session_state["step_idx"], len(opt_edges) - 1)]

            hud_col, mini_col = st.columns([1.65, 1.0])
            with hud_col:
                st.markdown(
                    f"""
                    <div class="hud-box">
                        <div style="font-size:0.82rem; color:#94A3B8; text-transform:uppercase; letter-spacing:1px;">
                            Suncity Active Cockpit Heads-Up Display (HUD) • Arrival {arr_clock_str}
                        </div>
                        <div style="font-size:1.75rem; font-weight:800; color:#FACC15; margin:4px 0;">
                            {turn_cmd} &nbsp; <span style="font-size:1.15rem; color:#38BDF8;">({next_dist_m} m)</span>
                        </div>
                        <div style="font-size:0.96rem; color:#F8FAFC; margin-bottom:10px;">
                            {turn_sub}
                        </div>
                        <div style="display:flex; gap:18px; flex-wrap:wrap; font-size:0.86rem; color:#CBD5E1;">
                            <span>🛣️ <b>Segment:</b> {curr_edge['road_name']}</span>
                            <span>🚗 <b>Flow:</b> {curr_edge['flow_vph']} veh/hr ({int(curr_edge['traffic']*100)}%)</span>
                            <span>📏 <b>Width:</b> {curr_edge['width_m']} m</span>
                            <span>🛡️ <b>Segment Risk:</b> {int(curr_edge['ml_risk']*100)}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                b1, b2, b3 = st.columns([1.25, 1.05, 1.3])
                if b1.button("▶️ Drive Next Segment (+Traffic Tick)", use_container_width=True):
                    if len(rem_path) > 1:
                        next_wp = rem_path[1]
                        st.session_state["current_node"] = next_wp
                        st.session_state["completed_path"].append(next_wp)
                        if dynamic_traffic:
                            st.session_state["traffic_tick"] += 1
                        st.rerun()
                if b2.button("🔄 Reset to Origin", use_container_width=True):
                    st.session_state["current_node"] = origin_id
                    st.session_state["completed_path"] = [origin_id]
                    st.session_state["reroute_events"] = []
                    st.session_state["last_planned_rem"] = None
                    st.rerun()
                b3.caption(f"At {SUNCITY_NODES[curr_node]['name']} • Heading {int(heading_deg % 360)}°")

            with mini_col:
                st.plotly_chart(
                    render_heading_up_minimap(edge_records, opt_path, profile, st.session_state["step_idx"], heading_deg),
                    use_container_width=True,
                )

            with st.expander("📋 Full Turn-by-Turn Corridor Breakdown", expanded=False):
                leg_rows = []
                for idx_e, e in enumerate(opt_edges):
                    cmd_i, sub_i, dist_m_i, _ = compute_turn_instruction(opt_path, idx_e)
                    eff_spd_i = compute_flow_speed_kmh(e["speed_lim"], e["traffic"], profile["speed_mult"])
                    sig_min_i = (SUNCITY_NODES[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
                    eta_i = (e["dist_km"] / eff_spd_i) * 60.0 + sig_min_i
                    leg_rows.append({
                        "Leg": idx_e + 1,
                        "From": f"{e['from']} ({SUNCITY_NODES[e['from']]['name']})",
                        "To": f"{e['to']} ({SUNCITY_NODES[e['to']]['name']})",
                        "Corridor": e["road_name"],
                        "Distance (km)": round(e["dist_km"], 2),
                        "Flow (veh/hr)": e["flow_vph"],
                        "Eff. Speed (km/h)": round(eff_spd_i, 1),
                        "Leg ETA (min)": round(eta_i, 1),
                        "ML Risk (%)": int(e["ml_risk"] * 100),
                        "Next Action": f"{cmd_i} ({dist_m_i} m)",
                    })
                st.dataframe(pd.DataFrame(leg_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: REAL-TIME ADAS TELEMETRY & XAI INSPECTOR
# ==============================================================================
with tab_xai:
    st.subheader("🔍 Point-in-Time ADAS Hazard Inference & Explainable AI (XAI)")
    preset_defaults = {
        "Custom Telemetry": ("Rain", "Radial Highway", "Evening Peak", 52, 210, 0.55, 0.35, 0.30, 9.0),
        "Monsoon School / Plaza Zone": ("Heavy Monsoon", "City Market Road", "Evening Peak", 42, 85, 0.82, 0.65, 0.88, 6.5),
        "Clear Outer Ring Cruise": ("Clear", "Outer Ring Arterial", "Daylight", 60, 480, 0.22, 0.08, 0.06, 11.0),
        "Night Fog Service Shortcut": ("Fog", "Service Shortcut", "Night", 38, 65, 0.45, 0.85, 0.55, 4.4),
    }

    def apply_xai_preset():
        chosen = st.session_state.get("xai_preset_radio", "Custom Telemetry")
        w, r, t, spd, vis, traf, pot, ped, wid = preset_defaults[chosen]
        st.session_state["xai_weather"] = w
        st.session_state["xai_road"] = r
        st.session_state["xai_time"] = t
        st.session_state["xai_speed"] = int(spd)
        st.session_state["xai_vis"] = int(vis)
        st.session_state["xai_width"] = float(wid)
        st.session_state["xai_traffic"] = float(traf)
        st.session_state["xai_pothole"] = float(pot)
        st.session_state["xai_ped"] = float(ped)

    if "xai_weather" not in st.session_state:
        st.session_state["xai_preset_radio"] = "Custom Telemetry"
        apply_xai_preset()

    st.radio(
        "Quick Scenario Presets:",
        list(preset_defaults.keys()),
        horizontal=True,
        key="xai_preset_radio",
        on_change=apply_xai_preset,
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        in_weather = st.selectbox("Weather", ["Clear", "Rain", "Heavy Monsoon", "Fog"], key="xai_weather")
        in_road = st.selectbox("Road Class", ["Outer Ring Arterial", "Radial Highway", "City Market Road", "Service Shortcut"], key="xai_road")
        in_time = st.selectbox("Time Window", ["Daylight", "Evening Peak", "Night"], key="xai_time")
    with p2:
        in_speed = st.slider("Vehicle Speed (km/h)", 10, 100, key="xai_speed")
        in_vis = st.slider("Visibility (meters)", 20, 600, key="xai_vis")
        in_width = st.slider("Lane Width (meters)", 3.5, 12.0, step=0.1, key="xai_width")
    with p3:
        in_traffic = st.slider("Traffic Density", 0.05, 0.99, step=0.01, key="xai_traffic")
        in_pothole = st.slider("Pothole Severity Index", 0.0, 1.0, step=0.01, key="xai_pothole")
        in_ped = st.slider("Pedestrian Density", 0.0, 1.0, step=0.01, key="xai_ped")

    sample_df = pd.DataFrame([{
        "weather": in_weather,
        "road_type": in_road,
        "time_of_day": in_time,
        "speed_kmh": float(in_speed),
        "visibility_m": float(in_vis),
        "traffic_density": float(in_traffic),
        "pothole_index": float(in_pothole),
        "pedestrian_density": float(in_ped),
        "lane_width_m": float(in_width),
    }])

    rf_prob = float(trained_models["Random Forest (120 Trees)"].predict_proba(sample_df)[0, 1])
    lr_prob, base_logit, contrib_df = explain_risk_xai(xai_pipeline, sample_df)

    c_res1, c_res2 = st.columns([1, 1.7])
    with c_res1:
        status_txt = "HIGH HAZARD — REROUTE / SLOW DOWN" if rf_prob >= 0.50 else "MODERATE / SAFE CORRIDOR"
        badge_col = "#EF4444" if rf_prob >= 0.50 else "#10B981"
        st.markdown(
            f"""
            <div class="cockpit-card" style="border-left: 5px solid {badge_col};">
                <div style="font-size:0.85rem; color:#94A3B8;">Random Forest Hazard Probability</div>
                <div style="font-size:2.3rem; font-weight:800; color:{badge_col};">{rf_prob*100:.1f}%</div>
                <div style="font-weight:700; color:#F8FAFC;">{status_txt}</div>
                <div style="font-size:0.82rem; color:#CBD5E1; margin-top:6px;">
                    Logistic Regression XAI Prob: <b>{lr_prob*100:.1f}%</b> • Intercept: {base_logit:.3f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_res2:
        fig_xai = go.Figure(go.Bar(
            x=contrib_df["LogOdds_Impact"],
            y=contrib_df["Feature"],
            orientation="h",
            marker_color=["#EF4444" if v > 0 else "#10B981" for v in contrib_df["LogOdds_Impact"]],
        ))
        fig_xai.update_layout(
            title=dict(text="XAI Log-Odds Feature Contributions (+ Increases Risk, − Reduces Risk)", font=dict(color="#F8FAFC", size=13.5)),
            paper_bgcolor="#0B1324",
            plot_bgcolor="#070D19",
            height=300,
            margin=dict(l=165, r=20, t=44, b=32),
            xaxis=dict(color="#E2E8F0", gridcolor="rgba(148,163,184,0.16)", zeroline=True, zerolinecolor="rgba(250,204,21,0.35)"),
            yaxis=dict(color="#F8FAFC", autorange="reversed", tickfont=dict(color="#F8FAFC", size=11)),
        )
        st.plotly_chart(fig_xai, use_container_width=True)

# ==============================================================================
# TAB 3: ML BENCHMARKING & 100K TELEMETRY INSIGHTS
# ==============================================================================
with tab_ml:
    st.subheader("📊 Unified Multi-Node ML Benchmarking (100,000 Telemetry Records)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    ins1, ins2 = st.columns(2)
    with ins1:
        risk_by_road = df_telemetry.groupby("road_type", as_index=False)["high_risk"].mean()
        risk_by_road["Risk_Pct"] = risk_by_road["high_risk"] * 100
        fig_r = go.Figure(go.Bar(x=risk_by_road["road_type"], y=risk_by_road["Risk_Pct"], marker_color="#38BDF8"))
        fig_r.update_layout(
            title="Observed High-Risk Rate by Suncity Road Class (%)",
            paper_bgcolor="#0B1324",
            plot_bgcolor="#070D19",
            height=300,
            margin=dict(l=45, r=20, t=44, b=32),
            xaxis=dict(color="#F8FAFC"),
            yaxis=dict(color="#94A3B8"),
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with ins2:
        risk_by_w = df_telemetry.groupby("weather", as_index=False)["high_risk"].mean()
        risk_by_w["Risk_Pct"] = risk_by_w["high_risk"] * 100
        fig_w = go.Figure(go.Bar(x=risk_by_w["weather"], y=risk_by_w["Risk_Pct"], marker_color="#FACC15"))
        fig_w.update_layout(
            title="Observed High-Risk Rate by Weather Regime (%)",
            paper_bgcolor="#0B1324",
            plot_bgcolor="#070D19",
            height=300,
            margin=dict(l=45, r=20, t=44, b=32),
            xaxis=dict(color="#F8FAFC"),
            yaxis=dict(color="#94A3B8"),
        )
        st.plotly_chart(fig_w, use_container_width=True)

# ==============================================================================
# PERSISTENT AUTHOR FOOTER
# ==============================================================================
st.markdown(
    """
    <div class="author-footer">
        ☀️ <b>Akhil's 7th Sense (Suncity Edition)</b> — Built & Designed by <span style="color:#FACC15; font-weight:700;">Karanam Akhil</span> (Roll No.: <b>25LS4005</b>) •
        MBA (Logistics & Supply Chain Management), Gati Shakti Vishwavidyalaya •
        Powered by Unified Multi-Node ML, Flow-to-Speed ETA &amp; Autonomous Dijkstra Spatial Routing
    </div>
    """,
    unsafe_allow_html=True,
)

# Auto-stream live traffic pulses every 3 seconds when toggled on
if auto_stream_live and dynamic_traffic:
    import time
    time.sleep(3)
    st.session_state["traffic_tick"] += 1
    st.rerun()
