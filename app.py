import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import sqlite3, hashlib, time
from sklearn.metrics import precision_recall_fscore_support

st.set_page_config(page_title="NIDS Dashboard", layout="wide")

st.markdown("""
<style>
.stApp{background:radial-gradient(circle at 15% 0%,#12204a 0%,#0b1220 45%)}
.hero{padding:26px 30px;border-radius:18px;margin-bottom:22px;background:linear-gradient(120deg,#0f3a7a 0%,#0b6e99 55%,#00b4d8 100%);box-shadow:0 10px 30px rgba(0,180,216,.25)}
.hero h1{margin:0;font-size:2rem;font-weight:800;color:#fff}
.hero p{margin:6px 0 0;color:#d6f3ff;font-size:.95rem}
[data-testid="stMetric"]{background:rgba(19,28,49,.85);border:1px solid #22304f;border-left:4px solid #00d4ff;border-radius:14px;padding:16px 18px;box-shadow:0 6px 18px rgba(0,0,0,.3);transition:transform .15s}
[data-testid="stMetric"]:hover{transform:translateY(-3px)}
[data-testid="stMetricValue"]{font-size:2rem;font-weight:800;color:#fff}
[data-testid="stMetricLabel"]{color:#8fa0c7;text-transform:uppercase;font-size:.75rem;letter-spacing:.08em}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:#131c31;border-radius:10px;padding:8px 18px;font-weight:600}
.stTabs [aria-selected="true"]{background:#00d4ff22;border:1px solid #00d4ff}
[data-testid="stPlotlyChart"]{background:rgba(19,28,49,.7);border:1px solid #22304f;border-radius:16px;padding:10px}
section[data-testid="stSidebar"]{background:#0a1228;border-right:1px solid #22304f}
.stButton>button,.stDownloadButton>button{background:linear-gradient(90deg,#0b6e99,#00b4d8);color:#fff;border:0;border-radius:10px;font-weight:700}
div[data-testid="stAlert"]{border-radius:12px}
[data-testid="stDataFrame"]{border:1px solid #22304f;border-radius:12px}
.block-container{padding-top:2rem}
</style>
""", unsafe_allow_html=True)

# ---------------- LOGIN / REGISTER ----------------
def db():
    con = sqlite3.connect("users.db")
    con.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT)")
    return con

def hash_pw(p):
    return hashlib.sha256(p.encode()).hexdigest()

if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.title("🛡️ NIDS Login")
    tab1, tab2 = st.tabs(["Login", "Register"])
    with tab1:
        u = st.text_input("Username", key="lu")
        p = st.text_input("Password", type="password", key="lp")
        if st.button("Login"):
            row = db().execute("SELECT password FROM users WHERE username=?", (u,)).fetchone()
            if row and row[0] == hash_pw(p):
                st.session_state.user = u
                st.rerun()
            else:
                st.error("Wrong username or password")
    with tab2:
        new_u = st.text_input("Choose username", key="ru")
        new_p = st.text_input("Choose password", type="password", key="rp")
        if st.button("Register"):
            if new_u and new_p:
                try:
                    con = db()
                    con.execute("INSERT INTO users VALUES (?, ?)", (new_u, hash_pw(new_p)))
                    con.commit()
                    st.success("Registered! Now log in.")
                except sqlite3.IntegrityError:
                    st.error("Username already exists")
            else:
                st.warning("Fill both fields")
    st.stop()

# ---------------- MODELS ----------------
@st.cache_resource
def load_files():
    nn = None
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
        nn = keras.Sequential([
            layers.Input(shape=(77,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.Dense(11, activation="softmax"),
        ])
        nn.load_weights("dl.weights.h5")
    except Exception as e:
        print("Neural network not loaded:", e)
        nn = None
    return (joblib.load("model.pkl"), joblib.load("scaler.pkl"),
            joblib.load("label_encoder.pkl"), joblib.load("features.pkl"), nn)

rf_model, scaler, le, features, nn_model = load_files()

SEVERITY = {
    "Benign": "None",
    "DDoS": "High", "DoS Hulk": "High", "DoS GoldenEye": "High",
    "DoS slowloris": "Medium", "DoS Slowhttptest": "Medium",
    "FTP-Patator": "High", "SSH-Patator": "High",
    "Web Attack": "High", "Bot": "High", "PortScan": "Low",
}
SEV_COLORS = {"None": "#2ecc71", "Low": "#f1c40f", "Medium": "#e67e22", "High": "#e74c3c"}
ACTIONS = {
    "DDoS": "Rate-limit traffic and block source IPs",
    "DoS Hulk": "Enable rate limiting and WAF rules",
    "DoS GoldenEye": "Limit connections per IP",
    "DoS slowloris": "Reduce connection timeouts",
    "DoS Slowhttptest": "Reduce connection timeouts",
    "FTP-Patator": "Lock account and enforce strong passwords",
    "SSH-Patator": "Enable fail2ban and key-based login",
    "Web Attack": "Check WAF logs and patch the web app",
    "Bot": "Isolate the infected host",
    "PortScan": "Monitor the source IP and close unused ports",
}

def predict(df, which="rf"):
    X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    Xs = scaler.transform(X)
    if which == "rf":
        proba = rf_model.predict_proba(Xs)
    else:
        proba = nn_model.predict(Xs, verbose=0)
    idx = proba.argmax(axis=1)
    out = pd.DataFrame({
        "Prediction": le.inverse_transform(idx),
        "Confidence (%)": (proba.max(axis=1) * 100).round(2),
    })
    out["Severity"] = out["Prediction"].map(SEVERITY).fillna("Medium")
    return out

def type_colors(names):
    palette = px.colors.qualitative.Bold
    cmap, i = {}, 0
    for n in sorted(names):
        if n == "Benign":
            cmap[n] = "#2ecc71"
        else:
            cmap[n] = palette[i % len(palette)]
            i += 1
    return cmap

def donut(series, title):
    c = series.value_counts().reset_index()
    c.columns = ["Traffic type", "count"]
    small = c["count"] / c["count"].sum() < 0.03
    if small.sum() > 1:
        other = pd.DataFrame([{"Traffic type": "Other (small)", "count": c.loc[small, "count"].sum()}])
        c = pd.concat([c[~small], other], ignore_index=True)
    cmap = type_colors(c["Traffic type"])
    cmap["Other (small)"] = "#95a5a6"
    fig = px.pie(c, names="Traffic type", values="count", hole=0.5, title=title,
                 color="Traffic type", color_discrete_map=cmap)
    fig.update_traces(textinfo="percent", textposition="inside")
    return fig

# ---------------- PAGE ----------------
st.markdown('<div class="hero"><h1>🛡️ AI-Based Network Intrusion Detection System</h1><p>Detects malicious network traffic and classifies the attack type using Machine Learning and Deep Learning</p></div>', unsafe_allow_html=True)

st.sidebar.write(f"👤 Logged in as: {st.session_state.user}")
if st.sidebar.button("Logout"):
    st.session_state.user = None
    st.rerun()

st.sidebar.header("Input")
source = st.sidebar.radio("Choose data source", ["Use sample data", "Upload CSV", "Live simulation"])
model_options = ["Random Forest", "Neural Network", "Compare both"] if nn_model is not None else ["Random Forest"]
model_choice = st.sidebar.selectbox("Model", model_options)
if nn_model is None:
    st.sidebar.warning("Neural network not loaded - using Random Forest only")
which = "nn" if model_choice == "Neural Network" else "rf"

# ---------------- LIVE SIMULATION ----------------
if source == "Live simulation":
    st.subheader("📡 Live Traffic Simulation")
    st.caption(f"Simulated stream using: {model_choice if model_choice != 'Compare both' else 'Random Forest'}")
    speed = st.sidebar.slider("Seconds per flow", 0.1, 2.0, 0.5)
    if st.sidebar.button("▶ Start"):
        data = pd.read_csv("sample_traffic.csv").sample(frac=1).reset_index(drop=True)
        alert_box, counter_box = st.empty(), st.empty()
        chart_box, table_box = st.empty(), st.empty()
        log, attacks_n = [], 0
        for i in range(min(60, len(data))):
            r = predict(data.iloc[[i]], which).iloc[0]
            if r["Prediction"] != "Benign":
                attacks_n += 1
            log.append({"Time": time.strftime("%H:%M:%S"), "Prediction": r["Prediction"],
                        "Confidence (%)": r["Confidence (%)"], "Severity": r["Severity"]})
            if r["Severity"] == "High":
                alert_box.error(f"🚨 {r['Prediction']} detected ({r['Confidence (%)']}% confidence) → "
                                f"{ACTIONS.get(r['Prediction'], 'Investigate')}")
            else:
                alert_box.success(f"Traffic: {r['Prediction']}")
            counter_box.metric("Flows analysed / attacks", f"{i + 1} / {attacks_n}")
            ldf = pd.DataFrame(log)
            ldf["Attack"] = (ldf["Prediction"] != "Benign").astype(int).cumsum()
            ldf["Flow"] = range(1, len(ldf) + 1)
            chart_box.plotly_chart(px.line(ldf, x="Flow", y="Attack", title="Cumulative attacks"),
                                   use_container_width=True, key=f"live{i}")
            table_box.dataframe(ldf.drop(columns=["Attack", "Flow"]).iloc[::-1], use_container_width=True)
            time.sleep(speed)
    else:
        st.info("Press ▶ Start in the sidebar to begin the simulation.")
    st.stop()

# ---------------- BATCH ANALYSIS ----------------
df = None
if source == "Upload CSV":
    file = st.sidebar.file_uploader("Upload network traffic CSV", type="csv")
    if file:
        df = pd.read_csv(file)
else:
    df = pd.read_csv("sample_traffic.csv")

if df is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

missing = [c for c in features if c not in df.columns]
if missing:
    st.error(f"CSV is missing {len(missing)} required columns, for example: {missing[:3]}")
    st.stop()

with st.spinner("Analysing traffic..."):
    res_rf = predict(df, "rf")
    res_nn = predict(df, "nn") if model_choice != "Random Forest" else None

result = res_nn if model_choice == "Neural Network" else res_rf

attacks = result[result["Prediction"] != "Benign"]
high = int((result["Severity"] == "High").sum())

t1, t2, t3 = st.tabs(["📊 Overview", "⚖️ Model Comparison", "🔎 Flow Details"])

# ----- Overview -----
with t1:
    st.caption(f"Showing results from: **{model_choice if model_choice != 'Compare both' else 'Random Forest'}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total flows", len(result))
    c2.metric("Attacks detected", len(attacks))
    c3.metric("Attack %", f"{len(attacks) / len(result) * 100:.1f}%")
    c4.metric("High severity", high)

    if high > 0:
        st.error(f"🚨 ALERT: {high} high-severity attacks detected!")
    else:
        st.success("No high-severity attacks detected.")

    left, right = st.columns(2)
    left.plotly_chart(donut(result["Prediction"], "Traffic breakdown"), use_container_width=True)

    sev = result["Severity"].value_counts().reset_index()
    sev.columns = ["Severity", "Count"]
    right.plotly_chart(px.bar(sev, x="Severity", y="Count", color="Severity",
                              color_discrete_map=SEV_COLORS, title="Severity levels"),
                       use_container_width=True)

    if len(attacks) > 0:
        l2, r2 = st.columns(2)
        top = attacks["Prediction"].value_counts().reset_index()
        top.columns = ["Attack", "Count"]
        l2.plotly_chart(px.bar(top, x="Count", y="Attack", orientation="h",
                               title="Top attack types", color_discrete_sequence=["#e74c3c"]),
                        use_container_width=True)
        r2.subheader("Recommended actions")
        for a in top["Attack"]:
            r2.markdown(f"- **{a}** → {ACTIONS.get(a, 'Investigate the source')}")

# ----- Model Comparison -----
with t2:
    if res_nn is None:
        st.info("Select **Compare both** (or Neural Network) in the sidebar Model box to see this tab.")
    else:
        agree_mask = res_rf["Prediction"] == res_nn["Prediction"]
        a1, a2, a3 = st.columns(3)
        a1.metric("Agreement", f"{agree_mask.mean() * 100:.1f}%")
        a2.metric("RF avg confidence", f"{res_rf['Confidence (%)'].mean():.1f}%")
        a3.metric("NN avg confidence", f"{res_nn['Confidence (%)'].mean():.1f}%")

        cl, cr = st.columns(2)
        cl.plotly_chart(donut(res_rf["Prediction"], "Random Forest"), use_container_width=True)
        cr.plotly_chart(donut(res_nn["Prediction"], "Neural Network"), use_container_width=True)

        conf = pd.concat([
            pd.DataFrame({"Confidence (%)": res_rf["Confidence (%)"], "Model": "Random Forest"}),
            pd.DataFrame({"Confidence (%)": res_nn["Confidence (%)"], "Model": "Neural Network"}),
        ])
        st.plotly_chart(px.histogram(conf, x="Confidence (%)", color="Model", barmode="overlay",
                                     nbins=30, opacity=0.7, title="Confidence distribution"),
                        use_container_width=True)

        label_col = next((c for c in df.columns if c.strip().lower() in ("true_label", "label", "true label")), None)
        if label_col:
            truth = df[label_col].astype(str).str.strip()
            acc = pd.DataFrame({
                "Model": ["Random Forest", "Neural Network"],
                "Accuracy (%)": [(res_rf["Prediction"].values == truth.values).mean() * 100,
                                 (res_nn["Prediction"].values == truth.values).mean() * 100],
            })
            st.plotly_chart(px.bar(acc, x="Model", y="Accuracy (%)", color="Model",
                                   title="Accuracy on this data"), use_container_width=True)

            st.subheader("Precision, Recall and F1-Score")
            metric_rows = []

            for name, predictions in [("Random Forest", res_rf["Prediction"]), ("Neural Network", res_nn["Prediction"])]:
                precision, recall, f1, _ = precision_recall_fscore_support(truth, predictions, average="weighted", zero_division=0)
                metric_rows.append({"Model": name, "Precision (%)": round(precision * 100, 2), "Recall (%)": round(recall * 100, 2), "F1-Score (%)": round(f1 * 100, 2)})

            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)                      

            for name, res in [("Random Forest", res_rf), ("Neural Network", res_nn)]:
                cm = pd.crosstab(truth.values, res["Prediction"].values)
                st.plotly_chart(
                    px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual"),
                              title=f"Confusion matrix: {name}"),
                    use_container_width=True)                      

        if hasattr(rf_model, "feature_importances_"):
            fi = pd.DataFrame({"Feature": features, "Importance": rf_model.feature_importances_})
            fi = fi.sort_values("Importance").tail(10)
            st.plotly_chart(px.bar(fi, x="Importance", y="Feature", orientation="h",
                                   title="Top 10 features (Random Forest)"),
                            use_container_width=True)

        st.subheader("Flows where the models disagree")
        dis = pd.DataFrame({"RF": res_rf["Prediction"], "RF conf (%)": res_rf["Confidence (%)"],
                            "NN": res_nn["Prediction"], "NN conf (%)": res_nn["Confidence (%)"]})[~agree_mask]
        st.dataframe(dis, use_container_width=True)

# ----- Flow Details -----
with t3:
    table = result.copy()
    f1, f2 = st.columns(2)
    types = f1.multiselect("Attack type", sorted(table["Prediction"].unique()))
    sevs = f2.multiselect("Severity", ["High", "Medium", "Low", "None"])
    if types:
        table = table[table["Prediction"].isin(types)]
    if sevs:
        table = table[table["Severity"].isin(sevs)]

    def color_sev(v):
        return f"background-color: {SEV_COLORS.get(v, 'white')}; color: black"

    styler = table.style
    apply_fn = styler.map if hasattr(styler, "map") else styler.applymap
    st.dataframe(apply_fn(color_sev, subset=["Severity"]), use_container_width=True)
    st.download_button("⬇ Download report (CSV)", table.to_csv(index=False).encode(),
                       "nids_report.csv", "text/csv")



# ----- SHAP explanation -----
@st.cache_resource
def get_explainer():
    import shap
    return shap.TreeExplainer(rf_model)

with t3:
    st.subheader("🔍 Explain a prediction (SHAP)")
    try:
        row_no = int(st.number_input("Row number to explain", 0, max(len(df) - 1, 1), 0))
        Xrow = scaler.transform(df[features].iloc[[row_no]].replace([np.inf, -np.inf], np.nan).fillna(0))
        pidx = int(rf_model.predict(Xrow)[0])
        sv = np.array(get_explainer().shap_values(Xrow))
        vals = sv[pidx][0] if sv.shape[0] == len(le.classes_) else sv[0, :, pidx]
        top_f = pd.DataFrame({"Feature": features, "Impact": vals})
        top_f = top_f.reindex(top_f["Impact"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
        st.write(f"Random Forest predicted **{le.classes_[pidx]}** for row {row_no}. "
                 "Longer bars mean that feature pushed the model more towards this answer.")
        st.markdown("**Why the model predicted it:**")
        for _, r in top_f.iloc[::-1].head(3).iterrows():
            val = df[r["Feature"]].iloc[row_no]
            direction = "pushed towards" if r["Impact"] > 0 else "pushed away from"
            st.markdown(f"- **{r['Feature']}** (value {val:,.2f}) {direction} **{le.classes_[pidx]}** (impact {r['Impact']:+.3f})")      
        st.plotly_chart(px.bar(top_f, x="Impact", y="Feature", orientation="h",
                               title="Top 10 reasons for this prediction"),
                        use_container_width=True)
    except Exception as e:
        st.info(f"SHAP explanation not available: {e}")