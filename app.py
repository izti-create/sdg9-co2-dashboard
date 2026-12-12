import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Vehicle CO2 Early Warning", page_icon="🌍", layout="wide")

CO2 = "CO2 Emissions(g/km)"
FEATURES_NUM = ["Engine Size(L)", "Cylinders", "model_sentiment", "model_rating",
                "brand_sentiment", "brand_rating", "review_sentiment", "review_rating"]
FEATURES_CAT = ["Vehicle Class", "Transmission", "Fuel Type"]


@st.cache_data
def load_data():
    df = pd.read_csv("master_final.csv")
    if "risk_probability" not in df.columns:      # fallback: score with the saved model
        import joblib
        model = joblib.load("model.pkl")
        df["risk_probability"] = model.predict_proba(df[FEATURES_NUM + FEATURES_CAT])[:, 1]
    return df


df = load_data()

# ---------------- Header ----------------
st.title("🌍 Vehicle CO2 Early Warning Dashboard")
st.caption("SDG 9: Industry, Innovation and Infrastructure | BIT34503 Data Science Project")

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
makes = st.sidebar.multiselect("Vehicle make", sorted(df["Make"].unique()),
                               default=sorted(df["Make"].unique())[:10])
classes = st.sidebar.multiselect("Vehicle class", sorted(df["Vehicle Class"].unique()),
                                 default=sorted(df["Vehicle Class"].unique()))
eng_min, eng_max = float(df["Engine Size(L)"].min()), float(df["Engine Size(L)"].max())
eng = st.sidebar.slider("Engine size (L)", eng_min, eng_max, (eng_min, eng_max), step=0.1)
default_thr = int(df[CO2].quantile(0.75))
co2_thr = st.sidebar.slider("CO2 warning threshold (g/km)", 100, 400, default_thr)
red_cut = st.sidebar.slider("Alert sensitivity: RED above probability", 0.50, 0.90, 0.66, 0.01)
amber_cut = round(red_cut / 2, 2)

f = df[df["Make"].isin(makes) & df["Vehicle Class"].isin(classes)
       & df["Engine Size(L)"].between(*eng)]

if f.empty:
    st.warning("No vehicles match the current filters. Please widen your selection.")
    st.stop()

mean_risk = f["risk_probability"].mean()
pct_alert = (f["risk_probability"] >= red_cut).mean() * 100

# ---------------- KPI cards ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Active selection", f"{f['Make'].nunique()} makes", f"{len(f):,} vehicles")
k2.metric("Average CO2 (g/km)", f"{f[CO2].mean():.0f}",
          f"{f[CO2].mean() - df[CO2].mean():+.0f} vs baseline")
k3.metric("Historical baseline (g/km)", f"{df[CO2].mean():.0f}")
k4.metric("Vehicles in RED alert", f"{pct_alert:.1f}%")

st.divider()

# ---------------- Fever chart + gauge ----------------
c1, c2 = st.columns([2, 1])

with c1:
    st.subheader("Fever chart: CO2 by engine size")
    g = f.groupby("Engine Size(L)")[CO2].mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Engine Size(L)"], y=g[CO2], mode="lines+markers",
                             name="Observed mean CO2", line=dict(color="#2a7f62")))
    fig.add_hline(y=co2_thr, line_dash="dash", line_color="red",
                  annotation_text=f"Warning limit ({co2_thr} g/km)")
    fig.update_layout(xaxis_title="Engine size (L)", yaxis_title="CO2 (g/km)",
                      height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

with c2:
    st.subheader("Early warning risk gauge")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=mean_risk * 100, number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
               "steps": [{"range": [0, amber_cut * 100], "color": "#4caf50"},
                         {"range": [amber_cut * 100, red_cut * 100], "color": "#ffb300"},
                         {"range": [red_cut * 100, 100], "color": "#e53935"}]}))
    gauge.update_layout(height=300, margin=dict(t=30, b=0))
    st.plotly_chart(gauge, width="stretch")
    st.caption("Average model probability of high CO2 for the selected vehicles.")

st.divider()

# ---------------- Diagnostic + prescriptive ----------------
d1, d2 = st.columns(2)

with d1:
    st.subheader("Diagnostic: what drives CO2?")
    num_cols = [c for c in [CO2] + FEATURES_NUM if c in f.columns]
    corr = f[num_cols].corr()
    heat = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, aspect="auto")
    heat.update_layout(height=380, margin=dict(t=10))
    st.plotly_chart(heat, width="stretch")

    sc = px.scatter(f, x="Engine Size(L)", y=CO2, color="Fuel Type", opacity=0.6)
    if f["Engine Size(L)"].nunique() > 1:
        m, b = np.polyfit(f["Engine Size(L)"], f[CO2], 1)
        xs = np.array([f["Engine Size(L)"].min(), f["Engine Size(L)"].max()])
        sc.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name="OLS trendline",
                                line=dict(color="black", dash="dash")))
    sc.update_layout(height=380, margin=dict(t=10))
    st.plotly_chart(sc, width="stretch")

with d2:
    st.subheader("Prescriptive: recommended action")
    if mean_risk >= red_cut:
        st.error("🔴 RED ALERT: Critical. Recommend an emission compliance audit and an "
                 "engine modernization grant for the selected group.")
    elif mean_risk >= amber_cut:
        st.warning("🟠 AMBER: Moderate. Review engine specifications and encourage "
                   "migration to more efficient models.")
    else:
        st.success("🟢 GREEN: Normal. Continue routine monitoring.")

    st.markdown("**Top 10 highest-risk vehicle groups**")
    top = (f.groupby(["Make", "Model"])["risk_probability"].mean()
             .sort_values(ascending=False).head(10).reset_index())
    top["risk_probability"] = (top["risk_probability"] * 100).round(1).astype(str) + "%"
    top.columns = ["Make", "Model", "Avg risk"]
    st.dataframe(top, width="stretch", hide_index=True)

    st.markdown("**Alert distribution**")
    cuts = pd.cut(f["risk_probability"], [-0.01, amber_cut, red_cut, 1.0],
                  labels=["GREEN", "AMBER", "RED"]).value_counts().reindex(["GREEN", "AMBER", "RED"])
    bar = px.bar(x=cuts.index, y=cuts.values, color=cuts.index,
                 color_discrete_map={"GREEN": "#4caf50", "AMBER": "#ffb300", "RED": "#e53935"},
                 labels={"x": "Alert level", "y": "Vehicles"})
    bar.update_layout(height=260, showlegend=False, margin=dict(t=10))
    st.plotly_chart(bar, width="stretch")
