import math
import heapq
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
# PAGE CONFIG & DARK NAVY / GOLD POLKA-DOT THEME
# ==============================================================================
st.set_page_config(
    page_title="Akhil's 7th Sense | Autonomous ADAS & Mahismati Spatial Nav",
    page_icon="🛡️",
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
            radial-gradient(rgba(250, 204, 21, 0.22) 1.5px, transparent 1.5px),
            radial-gradient(rgba(212, 175, 55, 0.12) 1.1px, #070D19 1.1px);
        background-size: 32px 32px;
        background-position: 0 0, 16px 16px;
        color: #F8FAFC !important;
    }
    [data-testid="stHeader"] {
        background-image: none !important;
        background-color: rgba(7, 13, 25, 0.85) !important;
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
        border-right: 1px solid rgba(250, 204, 21, 0.30);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(23, 37, 84, 0.94) 60%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(250, 204, 21, 0.50);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.50);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: 0.4px;
        margin: 0;
    }
    .hero-gold {
        color: #FACC15;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 4px;
    }
    .cockpit-card {
        background: rgba(15, 23, 42, 0.90);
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
        color: #FACC15;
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
        color: #CBD5E1;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. SYNTHETIC TELEMETRY (100,000 RECORDS) & ML PIPELINE (CACHED)
# ==============================================================================
@st.cache_data(show_spinner=False)
def generate_telemetry_dataset(n_rows: int = 100000, seed: int = 42) -> pd.DataFrame:
    """Generates 100,000 multi-factor ADAS & Mahismati congestion telemetry records."""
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
    # Fit SVM on a stratified 12k subset for instant cloud startup while keeping full 80k training on tree/linear models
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
# 2. MAHISMATHI (10 SQ KM) EXPANDED SPATIAL GRAPH, CONGESTION ZONES & ROUTER
# ==============================================================================
# 10 sq km city on a 3.162 km x 3.162 km plane (19 junctions, 34 bidirectional corridors, 3 congestion zones)
MAHISMATHI_NODES = {
    "N1": {"name": "North Gate Highway", "x": 1.58, "y": 3.05, "zone": "Highway Gateway", "signal_s": 15},
    "N2": {"name": "NE Industrial Ring", "x": 2.75, "y": 2.65, "zone": "Outer Ring", "signal_s": 10},
    "N3": {"name": "East Port Freight Hub", "x": 3.05, "y": 1.58, "zone": "Logistics Hub", "signal_s": 18},
    "N4": {"name": "SE Logistics Terminal", "x": 2.72, "y": 0.52, "zone": "Outer Ring", "signal_s": 12},
    "N5": {"name": "South Market Gate", "x": 1.58, "y": 0.15, "zone": "Highway Gateway", "signal_s": 20},
    "N6": {"name": "SW Residential Ring", "x": 0.45, "y": 0.55, "zone": "Outer Ring", "signal_s": 10},
    "N7": {"name": "West Tech Corridor", "x": 0.14, "y": 1.58, "zone": "IT & Commercial", "signal_s": 18},
    "N8": {"name": "NW Pharma & Aero Ring", "x": 0.46, "y": 2.62, "zone": "Outer Ring", "signal_s": 10},
    # Mid-Ring Arterial Connectors (new traffic data points)
    "M1": {"name": "North-East Logistics Interchange", "x": 2.25, "y": 2.38, "zone": "Mid-Ring Arterial", "signal_s": 22},
    "M2": {"name": "South-East Cold-Chain Junction", "x": 2.28, "y": 0.82, "zone": "Mid-Ring Arterial", "signal_s": 24},
    "M3": {"name": "South-West Metro Plaza", "x": 0.85, "y": 0.82, "zone": "Congestion Zone", "signal_s": 34},
    "M4": {"name": "North-West IT Park Flyover", "x": 0.86, "y": 2.34, "zone": "Mid-Ring Arterial", "signal_s": 20},
    # Inner Palace Ring & Busy Traffic Junctions
    "C1": {"name": "North Palace Circle", "x": 1.58, "y": 2.28, "zone": "Inner Ring", "signal_s": 28},
    "C2": {"name": "Kattappa East Cross", "x": 2.28, "y": 1.58, "zone": "Congestion Zone", "signal_s": 36},
    "C3": {"name": "Mahi South Underpass", "x": 1.58, "y": 0.88, "zone": "Inner Ring", "signal_s": 30},
    "C4": {"name": "Rajmata West Circle", "x": 0.88, "y": 1.58, "zone": "Congestion Zone", "signal_s": 40},
    # Core Citadel & Bazaar Shortcuts
    "H0": {"name": "Central Citadel Square", "x": 1.58, "y": 1.58, "zone": "Citadel Congestion Core", "signal_s": 48},
    "S1": {"name": "Old Market Lane", "x": 1.22, "y": 1.95, "zone": "Bazaar Shortcut", "signal_s": 22},
    "S2": {"name": "Canal Service Cut", "x": 1.96, "y": 1.18, "zone": "Service Lane", "signal_s": 18},
}

CONGESTION_ZONES = [
    {
        "name": "Central Citadel & Bazaar Congestion Zone",
        "x0": 1.05, "y0": 1.15, "x1": 2.12, "y1": 2.08,
        "fill": "rgba(239, 68, 68, 0.10)",
        "border": "rgba(239, 68, 68, 0.45)",
    },
    {
        "name": "West Tech & Rajmata Peak Bottleneck Zone",
        "x0": 0.58, "y0": 0.68, "x1": 1.12, "y1": 1.82,
        "fill": "rgba(245, 158, 11, 0.10)",
        "border": "rgba(245, 158, 11, 0.45)",
    },
    {
        "name": "East Port & Kattappa Freight Interchange Zone",
        "x0": 2.08, "y0": 1.25, "x1": 2.85, "y1": 2.05,
        "fill": "rgba(56, 189, 248, 0.08)",
        "border": "rgba(56, 189, 248, 0.40)",
    },
]

MAHISMATHI_EDGES = [
    # Outer Perimeter Ring (8 wide, smooth freight arterials)
    ("N1", "N2", "North-East Outer Ring", "Outer Ring Arterial", 11.0, 65, 1, 1, 0.18, 0.08),
    ("N2", "N3", "East Port Ringway", "Outer Ring Arterial", 11.5, 65, 0, 1, 0.22, 0.06),
    ("N3", "N4", "South-East Freight Ring", "Outer Ring Arterial", 11.5, 65, 1, 1, 0.20, 0.07),
    ("N4", "N5", "South Perimeter Ring", "Outer Ring Arterial", 11.0, 60, 1, 2, 0.25, 0.12),
    ("N5", "N6", "South-West Outer Ring", "Outer Ring Arterial", 11.0, 65, 1, 1, 0.18, 0.10),
    ("N6", "N7", "West Tech Ringway", "Outer Ring Arterial", 11.0, 60, 0, 1, 0.28, 0.14),
    ("N7", "N8", "North-West Outer Ring", "Outer Ring Arterial", 11.0, 65, 1, 1, 0.16, 0.08),
    ("N8", "N1", "North Citadel Ringway", "Outer Ring Arterial", 11.0, 65, 0, 1, 0.18, 0.08),

    # Primary Radial Spokes (4 Outer Gateways to Inner Ring)
    ("N1", "C1", "North Gate Radial", "Radial Highway", 9.5, 55, 1, 2, 0.35, 0.20),
    ("N3", "C2", "East Port Radial", "Radial Highway", 9.5, 55, 2, 2, 0.42, 0.22),
    ("N5", "C3", "South Market Radial", "Radial Highway", 9.0, 50, 2, 3, 0.48, 0.35),
    ("N7", "C4", "West Tech Radial", "Radial Highway", 9.5, 55, 1, 2, 0.45, 0.25),

    # Diagonal Mid-Ring Express Connectors (8 new traffic corridors bypassing Citadel Core)
    ("N2", "M1", "NE Industrial Spur", "Radial Highway", 9.5, 55, 1, 1, 0.26, 0.12),
    ("M1", "C1", "North Palace Connector", "Radial Highway", 8.8, 48, 2, 2, 0.36, 0.22),
    ("M1", "C2", "East Logistics Bypass", "Radial Highway", 9.0, 50, 1, 2, 0.34, 0.20),
    ("N4", "M2", "SE Terminal Express", "Radial Highway", 9.5, 55, 1, 1, 0.24, 0.14),
    ("M2", "C2", "Kattappa South Bypass", "Radial Highway", 8.8, 48, 2, 2, 0.38, 0.25),
    ("M2", "C3", "South Cold-Chain Link", "Radial Highway", 8.8, 48, 2, 2, 0.35, 0.24),
    ("N6", "M3", "SW Metro Arterial", "Radial Highway", 8.5, 45, 2, 3, 0.56, 0.42),
    ("M3", "C3", "Mahi West Connector", "City Market Road", 7.8, 40, 3, 3, 0.58, 0.45),
    ("M3", "C4", "Metro Plaza Feeder", "City Market Road", 7.6, 38, 3, 4, 0.64, 0.52),
    ("N8", "M4", "NW Pharma Flyover", "Radial Highway", 9.5, 55, 1, 1, 0.25, 0.12),
    ("M4", "C4", "Tech Park North Link", "Radial Highway", 8.8, 48, 2, 2, 0.42, 0.26),
    ("M4", "C1", "Royal North Bypass", "Radial Highway", 8.8, 48, 1, 2, 0.34, 0.20),

    # Inner Palace Ring (4 segments)
    ("C1", "C2", "NE Palace Boulevard", "Radial Highway", 8.5, 45, 2, 3, 0.48, 0.35),
    ("C2", "C3", "SE Palace Boulevard", "Radial Highway", 8.5, 45, 2, 3, 0.44, 0.30),
    ("C3", "C4", "SW Palace Boulevard", "Radial Highway", 8.5, 45, 3, 3, 0.54, 0.40),
    ("C4", "C1", "NW Palace Boulevard", "Radial Highway", 8.5, 45, 2, 3, 0.50, 0.38),

    # Core Citadel Cross-Spokes (4 high-congestion market avenues)
    ("C1", "H0", "North Citadel Avenue", "City Market Road", 7.2, 35, 2, 4, 0.68, 0.70),
    ("C2", "H0", "East Citadel Avenue", "City Market Road", 7.2, 35, 3, 4, 0.70, 0.72),
    ("C3", "H0", "South Citadel Underpass", "City Market Road", 7.0, 35, 3, 4, 0.65, 0.64),
    ("C4", "H0", "West Citadel Avenue", "City Market Road", 7.2, 35, 2, 4, 0.72, 0.75),

    # Narrow Shortcuts / Service Lanes (6 pothole-heavy shortcuts)
    ("C4", "S1", "West Bazaar Entry", "Service Shortcut", 4.6, 28, 6, 5, 0.60, 0.78),
    ("S1", "C1", "Old Market Lane", "Service Shortcut", 4.4, 25, 8, 6, 0.66, 0.85),
    ("S1", "H0", "Citadel Back Alley", "Service Shortcut", 4.2, 22, 7, 5, 0.62, 0.80),
    ("C2", "S2", "East Canal Cut", "Service Shortcut", 4.8, 30, 5, 4, 0.48, 0.55),
    ("S2", "C3", "Canal Service Cut", "Service Shortcut", 4.6, 28, 7, 5, 0.52, 0.60),
    ("S2", "H0", "South Citadel Service Cut", "Service Shortcut", 4.5, 25, 6, 5, 0.56, 0.65),
]

VEHICLE_PROFILES = {
    "Lifesaver (Ambulance / Emergency)": {
        "icon": "🚑",
        "min_width_m": 5.0,
        "w_time": 3.4,
        "w_width": 0.15,
        "w_surface": 0.15,
        "w_risk": 0.55,
        "speed_mult": 1.25,
        "signal_mult": 0.20,
        "color": "#EF4444",
        "desc": "Minimum response ETA; uses emergency signal preemption and direct radial/citadel cuts while avoiding flooded underpasses.",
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
        "desc": "Enforces >= 8.5 m arterial clearance; sweeps along Mahismati's Outer Perimeter Ring & Mid-Ring Bypasses, avoiding inner congestion zones.",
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
        "desc": "Protects two-wheeler stability by penalizing potholes, waterlogging, and high-risk congestion zones while maintaining fast delivery ETAs.",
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
        "desc": "Balanced multi-objective ADAS navigation weighing ETA, ride smoothness, congestion zones, and real-time ML hazard probability.",
    },
}


def build_mahismati_graph(
    ml_pipe: Pipeline,
    weather: str,
    time_of_day: str,
    flood_south: bool,
    gridlock_rajmata: bool,
    pothole_old_market: bool,
    citadel_congestion_surge: bool,
):
    """Builds bidirectional road segments scored by the selected ML model."""
    adj = {nid: [] for nid in MAHISMATHI_NODES}
    edge_records = []

    vis_map = {"Clear": 450.0, "Rain": 210.0, "Heavy Monsoon": 85.0, "Fog": 70.0}
    base_vis = vis_map[weather]

    batch_rows = []
    raw_edges = []

    for u, v, road_name, rtype, width_m, speed_lim, potholes, bumps, traffic, ped in MAHISMATHI_EDGES:
        n1, n2 = MAHISMATHI_NODES[u], MAHISMATHI_NODES[v]
        dist_km = math.hypot(n2["x"] - n1["x"], n2["y"] - n1["y"])

        eff_potholes = potholes + (9 if (pothole_old_market and "Market" in road_name) else 0)
        eff_traffic = traffic
        if gridlock_rajmata and (u in ("C4", "M3") or v in ("C4", "M3")):
            eff_traffic = min(0.98, eff_traffic + 0.34)
        if citadel_congestion_surge and (u == "H0" or v == "H0"):
            eff_traffic = min(0.99, eff_traffic + 0.28)

        flooded = bool(flood_south and ("South" in road_name or u == "C3" or v == "C3") and rtype != "Outer Ring Arterial")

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


def solve_route_dijkstra(adj: dict, start: str, goal: str, profile: dict, naive_distance_only: bool = False):
    """Finds optimal path and tracks rejected segments for XAI explanations."""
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

                eff_speed = max(8.0, e["speed_lim"] * profile["speed_mult"] * (1.0 - 0.58 * e["traffic"]))
                sig_min = (MAHISMATHI_NODES[nxt]["signal_s"] * profile["signal_mult"]) / 60.0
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


def summarize_route(edges_used: list, profile: dict):
    if not edges_used:
        return {"dist_km": 0.0, "eta_min": 0.0, "potholes": 0, "bumps": 0, "avg_risk": 0.0, "min_width": 0.0}
    dist_km = sum(e["dist_km"] for e in edges_used)
    eta_min = 0.0
    for e in edges_used:
        eff_speed = max(8.0, e["speed_lim"] * profile["speed_mult"] * (1.0 - 0.58 * e["traffic"]))
        sig_min = (MAHISMATHI_NODES[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
        eta_min += (e["dist_km"] / eff_speed) * 60.0 + sig_min
    potholes = sum(e["potholes"] for e in edges_used)
    bumps = sum(e["bumps"] for e in edges_used)
    avg_risk = float(np.mean([e["ml_risk"] for e in edges_used]))
    min_width = min(e["width_m"] for e in edges_used)
    return {
        "dist_km": round(dist_km, 2),
        "eta_min": round(eta_min, 1),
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
    n_curr = MAHISMATHI_NODES[curr_id]
    n_next = MAHISMATHI_NODES[next_id]

    seg_dist_m = int(round(math.hypot(n_next["x"] - n_curr["x"], n_next["y"] - n_curr["y"]) * 1000))
    heading_deg = math.degrees(math.atan2(n_next["x"] - n_curr["x"], n_next["y"] - n_curr["y"]))

    if step_idx + 2 >= len(path):
        return "⬆️ STRAIGHT TO GOAL", f"Final approach to {n_next['name']}", seg_dist_m, heading_deg

    after_id = path[step_idx + 2]
    n_after = MAHISMATHI_NODES[after_id]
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
# 3. PLOTLY VISUALIZATIONS (CITY MAP + ROTATING HEADING-UP RADAR MINI-MAP)
# ==============================================================================
def render_mahismati_city_map(
    edge_records: list,
    opt_path: list,
    naive_path: list,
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

    # Base road network colored by ML Risk & Traffic
    for e in edge_records:
        n1, n2 = MAHISMATHI_NODES[e["u"]], MAHISMATHI_NODES[e["v"]]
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
                f"Potholes: {e['potholes']} | Bumps: {e['bumps']}<br>"
                f"Traffic: {int(e['traffic']*100)}% | ML Hazard Risk: {int(e['ml_risk']*100)}%"
            ),
            showlegend=False,
        ))

    # Naive shortest path
    if len(naive_path) >= 2:
        nx = [MAHISMATHI_NODES[nid]["x"] for nid in naive_path]
        ny = [MAHISMATHI_NODES[nid]["y"] for nid in naive_path]
        fig.add_trace(go.Scatter(
            x=nx, y=ny,
            mode="lines",
            name="Naive Shortest Path",
            line=dict(color="#94A3B8", width=3, dash="dash"),
        ))

    # Optimal 7th Sense route
    if len(opt_path) >= 2:
        ox = [MAHISMATHI_NODES[nid]["x"] for nid in opt_path]
        oy = [MAHISMATHI_NODES[nid]["y"] for nid in opt_path]
        fig.add_trace(go.Scatter(
            x=ox, y=oy,
            mode="lines+markers",
            name=f"7th Sense Optimal ({profile['icon']})",
            line=dict(color=profile["color"], width=6),
            marker=dict(size=8, color=profile["color"]),
        ))

    # Junction nodes
    node_x = [d["x"] for d in MAHISMATHI_NODES.values()]
    node_y = [d["y"] for d in MAHISMATHI_NODES.values()]
    node_labels = [f"{nid}: {d['name']} ({d['zone']})" for nid, d in MAHISMATHI_NODES.items()]
    node_colors = [
        "#38BDF8" if nid == opt_path[0] else ("#FACC15" if nid == opt_path[-1] else "#CBD5E1")
        for nid in MAHISMATHI_NODES
    ]
    node_sizes = [14 if nid in (opt_path[0], opt_path[-1]) else 9 for nid in MAHISMATHI_NODES]

    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=list(MAHISMATHI_NODES.keys()),
        textposition="top center",
        textfont=dict(color="#F8FAFC", size=10),
        hovertext=node_labels,
        hoverinfo="text",
        marker=dict(size=node_sizes, color=node_colors, line=dict(color="#0F172A", width=1.5)),
        name="Mahismati Junctions (19)",
    ))

    # Active Vehicle Marker
    if opt_path:
        curr_nid = opt_path[min(step_idx, len(opt_path) - 1)]
        vx, vy = MAHISMATHI_NODES[curr_nid]["x"], MAHISMATHI_NODES[curr_nid]["y"]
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
            text="Mahismati Autonomous Navigation Grid (10 km² • 19 Junctions • 34 Corridors)",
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
    cx, cy = MAHISMATHI_NODES[curr_nid]["x"], MAHISMATHI_NODES[curr_nid]["y"]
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
        n1, n2 = MAHISMATHI_NODES[e["u"]], MAHISMATHI_NODES[e["v"]]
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
        pts = [to_local(MAHISMATHI_NODES[n]["x"], MAHISMATHI_NODES[n]["y"]) for n in rem_nodes]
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
# 4. MAIN APPLICATION LAYOUT
# ==============================================================================
df_telemetry, trained_models, metrics_df, num_cols, cat_cols = train_7th_sense_models()
xai_pipeline = trained_models["Logistic Regression (XAI)"]

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🛡️ Akhil's <span class="hero-gold">7th Sense</span> — Autonomous ADAS & Mahismati Spatial Navigation</div>
        <div class="hero-sub">
            100,000 Telemetry Records • Random Forest, Gradient Boosting, Logistic Regression (XAI), Decision Tree & SVM • 10 km² Mahismati Cockpit HUD
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🎛️ Vehicle & ML Scoring Engine")
    vehicle_choice = st.selectbox("Vehicle Class Profile", list(VEHICLE_PROFILES.keys()), index=0)
    profile = VEHICLE_PROFILES[vehicle_choice]
    st.caption(f"{profile['icon']} {profile['desc']}")

    active_scorer_name = st.selectbox(
        "Active ML Risk Scoring Model",
        list(trained_models.keys()),
        index=0,  # Random Forest (120 Trees) default for spatial hazard scoring!
    )
    active_scorer_pipe = trained_models[active_scorer_name]

    node_options = {f"{nid} — {d['name']}": nid for nid, d in MAHISMATHI_NODES.items()}
    origin_label = st.selectbox("Origin Node", list(node_options.keys()), index=6)  # N7 West Tech Corridor
    dest_label = st.selectbox("Destination Node", list(node_options.keys()), index=2)  # N3 East Port Freight Hub
    origin_id = node_options[origin_label]
    dest_id = node_options[dest_label]

    st.markdown("---")
    st.markdown("### 🌦️ Traffic, Congestion & Disruptions")
    env_weather = st.selectbox("Weather Condition", ["Clear", "Rain", "Heavy Monsoon", "Fog"], index=1)
    env_time = st.selectbox("Time of Day", ["Daylight", "Evening Peak", "Night"], index=1)

    show_zones = st.checkbox("🗺️ Show Congestion Zones on Map", value=True)
    citadel_congestion_surge = st.checkbox("🏙️ Citadel & Bazaar Traffic Surge", value=True)
    gridlock_rajmata = st.checkbox("🚦 Peak Gridlock: Rajmata & Metro (C4/M3)", value=True)
    pothole_old_market = st.checkbox("🕳️ Pothole Cluster: Old Market Lane", value=True)
    flood_south = st.checkbox("🌊 Monsoon Flood: South Underpass", value=False)

tab_nav, tab_xai, tab_ml = st.tabs([
    "🧭 Mahismati Autonomous Navigation & Cockpit HUD",
    "🔍 Real-Time ADAS Telemetry & XAI Inspector",
    "📊 ML Benchmarking & 100k Telemetry Insights",
])

# ==============================================================================
# TAB 1: MAHISMATHI AUTONOMOUS NAVIGATION & COCKPIT HUD
# ==============================================================================
with tab_nav:
    adj, edge_records = build_mahismati_graph(
        active_scorer_pipe,
        env_weather,
        env_time,
        flood_south,
        gridlock_rajmata,
        pothole_old_market,
        citadel_congestion_surge,
    )

    if origin_id == dest_id:
        st.warning("Origin and Destination are identical. Please pick two different Mahismati junctions in the sidebar.")
    else:
        opt_path, opt_edges, rejected_reasons = solve_route_dijkstra(adj, origin_id, dest_id, profile, naive_distance_only=False)
        naive_path, naive_edges, _ = solve_route_dijkstra(adj, origin_id, dest_id, profile, naive_distance_only=True)

        if not opt_path:
            st.error("No feasible route found under current flood/width constraints for this vehicle class.")
        else:
            disruption_sig = f"{env_weather}|{env_time}|{flood_south}|{gridlock_rajmata}|{pothole_old_market}|{citadel_congestion_surge}"
            route_sig = f"{origin_id}->{dest_id}:{vehicle_choice}:{active_scorer_name}:{disruption_sig}"
            if st.session_state.get("route_sig") != route_sig:
                st.session_state["route_sig"] = route_sig
                st.session_state["step_idx"] = 0
            st.session_state["step_idx"] = min(st.session_state.get("step_idx", 0), max(0, len(opt_path) - 1))

            opt_stats = summarize_route(opt_edges, profile)
            naive_stats = summarize_route(naive_edges, profile)

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("7th Sense ETA", f"{opt_stats['eta_min']} min", f"{round(opt_stats['eta_min'] - naive_stats['eta_min'], 1)} min vs shortest")
            k2.metric("Route Distance", f"{opt_stats['dist_km']} km", f"{round(opt_stats['dist_km'] - naive_stats['dist_km'], 2)} km vs shortest")
            k3.metric("Potholes / Bumps", f"{opt_stats['potholes']} / {opt_stats['bumps']}", f"{opt_stats['potholes'] - naive_stats['potholes']} potholes")
            k4.metric("Avg ML Hazard Risk", f"{opt_stats['avg_risk']}%", f"{round(opt_stats['avg_risk'] - naive_stats['avg_risk'], 1)}% vs shortest")
            k5.metric("Min Lane Width", f"{opt_stats['min_width']} m", f"Req: >= {profile['min_width_m']} m")

            col_map, col_xai_side = st.columns([2.25, 1.0])
            with col_map:
                st.plotly_chart(
                    render_mahismati_city_map(
                        edge_records, opt_path, naive_path, profile, st.session_state["step_idx"], show_zones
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
                            <b>Chosen Corridor:</b><br>{' → '.join([MAHISMATHI_NODES[n]['name'] for n in opt_path])}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if rejected_reasons:
                    st.markdown("**Why Alternative Shortcuts Were Rejected:**")
                    for reason in rejected_reasons[:6]:
                        st.markdown(f"- {reason}")
                else:
                    st.success("All primary corridors clear; optimal path selected on weighted ETA + smoothness + ML safety.")

            st.markdown("---")
            turn_cmd, turn_sub, next_dist_m, heading_deg = compute_turn_instruction(opt_path, st.session_state["step_idx"])
            curr_edge = opt_edges[min(st.session_state["step_idx"], len(opt_edges) - 1)]

            hud_col, mini_col = st.columns([1.65, 1.0])
            with hud_col:
                st.markdown(
                    f"""
                    <div class="hud-box">
                        <div style="font-size:0.82rem; color:#94A3B8; text-transform:uppercase; letter-spacing:1px;">
                            7th Sense Active Cockpit Heads-Up Display (HUD) • Scored by {active_scorer_name}
                        </div>
                        <div style="font-size:1.75rem; font-weight:800; color:#FACC15; margin:4px 0;">
                            {turn_cmd} &nbsp; <span style="font-size:1.15rem; color:#38BDF8;">({next_dist_m} m)</span>
                        </div>
                        <div style="font-size:0.96rem; color:#F8FAFC; margin-bottom:10px;">
                            {turn_sub}
                        </div>
                        <div style="display:flex; gap:18px; flex-wrap:wrap; font-size:0.86rem; color:#CBD5E1;">
                            <span>🛣️ <b>Segment:</b> {curr_edge['road_name']}</span>
                            <span>📏 <b>Width:</b> {curr_edge['width_m']} m</span>
                            <span>🚦 <b>Traffic:</b> {int(curr_edge['traffic']*100)}%</span>
                            <span>🛡️ <b>Segment Risk:</b> {int(curr_edge['ml_risk']*100)}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                b1, b2, b3 = st.columns([1, 1, 1.4])
                if b1.button("▶️ Step Next Waypoint", use_container_width=True):
                    if st.session_state["step_idx"] < len(opt_path) - 1:
                        st.session_state["step_idx"] += 1
                        st.rerun()
                if b2.button("🔄 Reset to Origin", use_container_width=True):
                    st.session_state["step_idx"] = 0
                    st.rerun()
                b3.caption(f"Waypoint {st.session_state['step_idx'] + 1} of {len(opt_path)} • Heading {int(heading_deg % 360)}°")

            with mini_col:
                st.plotly_chart(
                    render_heading_up_minimap(edge_records, opt_path, profile, st.session_state["step_idx"], heading_deg),
                    use_container_width=True,
                )

            with st.expander("📋 Full Turn-by-Turn Corridor Breakdown", expanded=False):
                leg_rows = []
                for idx_e, e in enumerate(opt_edges):
                    cmd_i, sub_i, dist_m_i, _ = compute_turn_instruction(opt_path, idx_e)
                    eff_spd_i = max(8.0, e["speed_lim"] * profile["speed_mult"] * (1.0 - 0.58 * e["traffic"]))
                    sig_min_i = (MAHISMATHI_NODES[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
                    eta_i = (e["dist_km"] / eff_spd_i) * 60.0 + sig_min_i
                    leg_rows.append({
                        "Leg": idx_e + 1,
                        "From": f"{e['from']} ({MAHISMATHI_NODES[e['from']]['name']})",
                        "To": f"{e['to']} ({MAHISMATHI_NODES[e['to']]['name']})",
                        "Corridor": e["road_name"],
                        "Distance (km)": round(e["dist_km"], 2),
                        "Est. Time (min)": round(eta_i, 1),
                        "Traffic (%)": int(e["traffic"] * 100),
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
        "Monsoon School / Market Zone": ("Heavy Monsoon", "City Market Road", "Evening Peak", 42, 85, 0.82, 0.65, 0.88, 6.5),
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
            title="XAI Log-Odds Feature Contributions (+ Increases Risk, − Reduces Risk)",
            paper_bgcolor="#0B1324",
            plot_bgcolor="#070D19",
            height=270,
            margin=dict(l=165, r=20, t=44, b=32),
            xaxis=dict(color="#94A3B8", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(color="#F8FAFC", autorange="reversed"),
        )
        st.plotly_chart(fig_xai, use_container_width=True)

# ==============================================================================
# TAB 3: ML BENCHMARKING & 100K TELEMETRY INSIGHTS
# ==============================================================================
with tab_ml:
    st.subheader("📊 Supervised ML Benchmarking (100,000 Telemetry Records)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    ins1, ins2 = st.columns(2)
    with ins1:
        risk_by_road = df_telemetry.groupby("road_type", as_index=False)["high_risk"].mean()
        risk_by_road["Risk_Pct"] = risk_by_road["high_risk"] * 100
        fig_r = go.Figure(go.Bar(x=risk_by_road["road_type"], y=risk_by_road["Risk_Pct"], marker_color="#38BDF8"))
        fig_r.update_layout(
            title="Observed High-Risk Rate by Mahismati Road Class (%)",
            paper_bgcolor="#0B1324",
            plot_bgcolor="#070D19",
            height=300,
            margin=dict(l=10, r=10, t=38, b=10),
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
            margin=dict(l=10, r=10, t=38, b=10),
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
        🛡️ <b>Akhil's 7th Sense</b> — Built & Designed by <span style="color:#FACC15; font-weight:700;">Karanam Akhil</span> (Roll No.: <b>25LS4005</b>) •
        MBA (Logistics & Supply Chain Management), Gati Shakti Vishwavidyalaya •
        Powered by Random Forest, Gradient Boosting, Logistic Regression (XAI), Decision Trees, SVM & Dijkstra Spatial Routing
    </div>
    """,
    unsafe_allow_html=True,
)
