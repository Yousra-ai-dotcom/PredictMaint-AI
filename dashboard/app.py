import os
import io
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="PredictMaint AI", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {border-right:1px solid #e1e7ee;}
[data-testid="stMetric"] {background:white; border:1px solid #e2e9ef; padding:16px; border-radius:12px;}
.block-container {padding-top:2rem; max-width:1400px;}
h1,h2,h3 {letter-spacing:-.025em;}
</style>
""", unsafe_allow_html=True)
BASE = os.getenv("PREDICTMAINT_API", "http://localhost:8000").rstrip("/")

def request(path, body=None):
    response = requests.get(BASE+path, timeout=120) if body is None else requests.post(BASE+path, json=body, timeout=120)
    if not response.ok:
        raise ValueError(f"API {response.status_code}: {response.text[:500]}")
    return response.json()

st.sidebar.title("PredictMaint AI")
st.sidebar.caption("ENGINE HEALTH · RUL")
page = st.sidebar.radio("Navigation", ["Vue d’ensemble", "Analyse moteur", "Benchmark", "Explicabilité"])
st.sidebar.divider()
st.sidebar.caption("Prototype de recherche, non validé pour la maintenance réelle.")
try:
    meta = request("/models")
except (ValueError, requests.RequestException) as exc:
    st.title("PredictMaint AI")
    st.warning("Aucun modèle accessible. Entraîne les modèles et démarre FastAPI, puis actualise cette page.")
    st.code("python -m predictmaint.train --models linear,random_forest --quick\nuvicorn api.main:app --port 8000", language="bash")
    st.caption(str(exc))
    st.stop()

st.sidebar.write(f"Dataset : **{meta['config']['subset']}**")
st.sidebar.caption(f"Source : {meta['source']}")
names = [m["model"] for m in meta["models"]]
model = st.sidebar.selectbox("Modèle de prédiction", names, index=names.index(meta["best_model"]))
if meta["quick"] or meta["source"] != "NASA C-MAPSS":
    st.warning("Mode rapide ou données synthétiques : résultats de démonstration, pas de benchmark scientifique final.")
st.title(page)
st.caption("Suivi de dégradation · durée de vie restante en cycles · données observées")
if page == "Benchmark":
    st.subheader("Performance sur les moteurs non vus")
    st.caption("Le meilleur modèle est choisi uniquement selon le RMSE de validation. Le test est réservé à l’évaluation.")
    rows = [{"Modèle":m["model"], "Famille":m["family"], "RMSE validation":m["validation"]["rmse"],
             "RMSE test":m["test"]["rmse"], "MAE test":m["test"]["mae"], "R² test":m["test"]["r2"],
             "Score NASA":m["test"]["nasa_score"], "Temps (s)":m["fit_and_eval_seconds"]} for m in meta["models"]]
    metrics = pd.DataFrame(rows).sort_values("RMSE validation")
    a,b,c = st.columns(3)
    a.metric("Modèle retenu", meta["best_model"])
    b.metric("Moteurs validation", meta["validation_engines"])
    c.metric("Moteurs test", meta["test_engines"])
    st.plotly_chart(px.bar(metrics, x="Modèle", y=["RMSE validation","RMSE test"], barmode="group",
                          color_discrete_sequence=["#087F8C","#95B9D1"], labels={"value":"RMSE (cycles)"}), width="stretch")
    st.dataframe(metrics, hide_index=True, width="stretch")
    st.download_button("Exporter les métriques CSV", metrics.to_csv(index=False), "benchmark.csv", "text/csv")
    pred = pd.DataFrame(request("/benchmark"))
    fig = px.scatter(pred, x="actual_rul", y=model, hover_data=["engine_id"], labels={"actual_rul":"RUL réelle",model:"RUL prédite"})
    top = float(max(pred.actual_rul.max(), pred[model].max()))
    fig.add_shape(type="line", x0=0,y0=0,x1=top,y1=top,line=dict(dash="dash",color="#789"))
    st.plotly_chart(fig, width="stretch")
    history = request("/history")
    if model in history:
        st.subheader("Courbe d’apprentissage")
        st.plotly_chart(px.line(pd.DataFrame(history[model]), x="epoch", y="val_rmse", markers=True,
                               labels={"val_rmse":"RMSE de validation","epoch":"Époque"}), width="stretch")
    st.stop()

uploaded = st.sidebar.file_uploader("Importer un CSV capteurs", type=["csv"])
try:
    if uploaded:
        raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        from predictmaint.data import validate
        raw = validate(raw)
    else:
        raw = pd.DataFrame(request("/sample"))
    if len(raw) > 50000:
        st.info("Pour cette démonstration, sélection des 100 premiers moteurs (limite API 50 000 lignes).")
        raw = raw[raw.engine_id.isin(raw.engine_id.unique()[:100])]
    if len(raw) > 50000:
        raise ValueError("CSV trop volumineux : filtre les moteurs avant import.")
    st.caption("Source : " + ("CSV importé" if uploaded else "Trajectoires test incluses dans les artefacts (sans RUL réelle)"))
    @st.cache_data(ttl=120, show_spinner="Calcul des prédictions…")
    def cached_prediction(csv_text, selected, timeline, endpoint):
        frame = pd.read_csv(io.StringIO(csv_text))
        return pd.DataFrame(request("/predict", {"rows":frame.to_dict("records"),"model":selected,"timeline":timeline})["predictions"])
    if page == "Vue d’ensemble":
        pred = cached_prediction(raw.to_csv(index=False), model, False, BASE)
        a,b,c,d = st.columns(4)
        a.metric("Moteurs analysés", len(pred))
        b.metric("RUL médiane", f"{pred.rul.median():.1f} cycles")
        c.metric("Critiques", int((pred.status=="Critical").sum()))
        d.metric("Anomalies", int(pred.anomaly.sum()))
        left,right = st.columns([2,1])
        with left:
            st.subheader("Priorités de maintenance")
            top = pred.nsmallest(15,"rul").assign(moteur=lambda d: d.engine_id.astype(str))
            fig = px.bar(top, x="rul", y="moteur", color="status", orientation="h",
                         color_discrete_map={"Critical":"#C94B50","Watch":"#E8AB47","Normal":"#087F8C"},
                         labels={"rul":"RUL (cycles)","moteur":"Moteur"})
            fig.update_yaxes(autorange="reversed",type="category")
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("État du parc")
            st.plotly_chart(px.pie(pred, names="status", hole=.65, color="status",
                             color_discrete_map={"Critical":"#C94B50","Watch":"#E8AB47","Normal":"#087F8C"}), width="stretch")
        st.subheader("Inventaire des prédictions")
        st.dataframe(pred.sort_values("rul"), hide_index=True, width="stretch")
        st.download_button("Exporter les prédictions", pred.to_csv(index=False), "predictions.csv","text/csv")
        st.caption("Les seuils d’alerte sont des règles configurables, et non des probabilités de panne.")
    else:
        engine = st.selectbox("Moteur", sorted(raw.engine_id.unique()))
        sub = raw[raw.engine_id == engine]
        if page == "Analyse moteur":
            pred = cached_prediction(sub.to_csv(index=False), model, True, BASE)
            last = pred.iloc[-1]
            a,b,c = st.columns(3)
            a.metric("RUL estimée", f"{last.rul:.1f} cycles")
            b.metric("État", last.status)
            c.metric("Anomalie", "Oui" if last.anomaly else "Non")
            st.plotly_chart(px.line(pred,x="cycle",y="rul",labels={"rul":"RUL prédite (cycles)"}),width="stretch")
            sensors = st.multiselect("Capteurs", [s for s in sub if s.startswith("sensor_")], default=["sensor_2","sensor_4"])
            if sensors:
                st.plotly_chart(px.line(sub, x="cycle", y=sensors, facet_row=None, labels={"value":"Mesure brute"}),width="stretch")
            st.plotly_chart(px.line(pred,x="cycle",y="anomaly_score",labels={"anomaly_score":"Score d’anomalie"}),width="stretch")
        else:
            st.caption("SHAP explique la prédiction brute d’un modèle à arbres, pas la causalité physique ni un autre modèle.")
            options = [n for n in names if n in ("random_forest","xgboost")]
            if not options:
                st.info("Entraîne Random Forest ou XGBoost pour activer SHAP.")
            else:
                tree = st.selectbox("Modèle à expliquer",options)
                if st.button("Calculer les contributions", type="primary"):
                    explanation = request("/explain",{"rows":sub.to_dict("records"),"model":tree,"engine_id":int(engine)})
                    st.metric("Prédiction brute",f"{explanation['raw_prediction']:.2f} cycles")
                    st.caption(f"Valeur de référence SHAP : {explanation['base_value']:.2f} cycles. Top 15 contributions seulement.")
                    shap_df = pd.DataFrame(explanation["features"]).sort_values("shap")
                    st.plotly_chart(px.bar(shap_df,x="shap",y="feature",orientation="h",
                                          color=shap_df.shap>0,color_discrete_map={True:"#087F8C",False:"#C94B50"},
                                          labels={"shap":"Contribution (cycles)","feature":"Variable"}),width="stretch")
except (ValueError, requests.RequestException) as exc:
    st.error(str(exc))
