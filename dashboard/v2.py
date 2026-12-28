"""PredictMaint AI — V2.1 dashboard. Uses the unchanged V2 gateway."""
import io
import os
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from predictmaint.data import validate
from predictmaint.v2_pdf import report_pdf

st.set_page_config(page_title="PredictMaint AI | Fleet intelligence",page_icon="⚙️",layout="wide")

CSS = """
<style>
:root {--ink:#142638;--muted:#526778;--teal:#087f83;--line:#dce5ec;}
.block-container {padding:4.5rem 2.6rem 3rem;max-width:1530px}
[data-testid="stHeader"] {background:rgba(242,245,248,.9);border-bottom:1px solid #e6ebf0}
[data-testid="stSidebar"] {border-right:0; min-width:265px;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1.1rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:10px 11px; border-radius:9px; margin:2px 0; width:100%; cursor:pointer;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#24495a;border-left:3px solid #55d1bc;padding-left:8px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#20394d}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {opacity:1;color:#adbfcb}
[data-testid="stSidebar"] hr {border-color:#365063;margin:1.1rem 0}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {border:1px dashed #536c7b;border-radius:10px}
.pm-brand {display:flex;align-items:center;gap:12px;margin:8px 0 25px}
.pm-logo {width:38px;height:38px;display:flex;align-items:center;justify-content:center;background:#49c9bc;color:#112a36;border-radius:10px;font-size:24px;font-weight:900}
.pm-brand-name {font-size:20px;line-height:1.05;font-weight:750;letter-spacing:-.6px;color:#f5fafb}
.pm-brand-sub {font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:#a3bac6;margin-top:5px}
.pm-side-title {font-size:10px;letter-spacing:1.7px;text-transform:uppercase;font-weight:700;color:#9ab0bd;margin:10px 0 6px}
.pm-build {line-height:1.6;font-size:12px;color:#b3c6d0}
.pm-header {display:flex;justify-content:space-between;align-items:flex-end;gap:14px;margin:.1rem 0 1.15rem;border-bottom:1px solid #dce5ec;padding-bottom:18px}
.pm-breadcrumb {font-size:12px;font-weight:650;color:#62788a;margin-bottom:8px}
.pm-title {font-size:34px;font-weight:760;color:#142638;line-height:1.12;letter-spacing:-1px;margin:0}
.pm-context {color:#536b7a;font-size:13px;margin-top:7px}
.pm-tags {display:flex;flex-wrap:wrap;justify-content:flex-end;gap:7px;max-width:42%}
.pm-tag {display:inline-flex;align-items:center;white-space:nowrap;font-size:11px;color:#335468;background:#fff;border:1px solid #dce5ec;border-radius:7px;padding:7px 10px;font-weight:650}
.pm-tag-live {background:#e4f5f0;color:#17665e;border-color:#cce8df}
.pm-dot {height:7px;width:7px;border-radius:100%;background:#079e83;margin-right:6px}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-color:#dce5ec!important;border-radius:14px!important;box-shadow:0 2px 6px rgba(23,46,67,.035);}
[data-testid="stVerticalBlockBorderWrapper"] > div {padding:3px 4px}
[data-testid="stMetric"] {padding:1px 0 0}
[data-testid="stMetricLabel"] {font-size:13px;color:#526778}
[data-testid="stMetricValue"] {font-weight:740;font-size:32px;letter-spacing:-1px;color:#142638}
.pm-kpi {display:flex;justify-content:space-between;align-items:center;margin:0 0 4px}
.pm-kpi-type {font-size:10px;letter-spacing:1.15px;font-weight:750;text-transform:uppercase;color:#65798a}
.pm-kpi-icon {width:31px;height:31px;border-radius:8px;display:flex;align-items:center;justify-content:center;background:#e5f4f2;color:#087f83;font-size:15px;font-weight:800}
.pm-kpi-icon-warn {background:#fff1dc;color:#a36b14}
.pm-kpi-icon-danger {background:#fbe7e8;color:#b43b49}
.pm-kpi-foot {font-size:12px;color:#62788a;margin-top:3px;min-height:17px}
.pm-panel-title {font-size:16px;letter-spacing:-.3px;font-weight:740;color:#142638;margin:0}
.pm-panel-desc {font-size:12px;color:#617788;margin:3px 0 10px}
.pm-subsection {font-size:19px;font-weight:720;letter-spacing:-.35px;color:#142638;margin:10px 0 0}
.pm-source {font-size:12px;color:#62788a;margin:-4px 0 2px}
.pm-hint {font-size:12px;color:#62788a}
.pm-status-strip {display:flex;gap:16px;flex-wrap:wrap;border-top:1px solid #e5ebf0;padding-top:12px;margin-top:2px}
.pm-status {flex:1;min-width:80px}
.pm-status b {font-size:22px;line-height:1;color:#142638;display:block;margin-top:4px}
.pm-status span {font-size:12px;color:#506778;}
.pm-status i {display:inline-block;width:8px;height:8px;border-radius:3px;margin-right:6px}
[data-testid="stDataFrame"] {border-radius:9px;overflow:hidden}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button {border-radius:8px;font-weight:650;min-height:42px}
h1,h2,h3 {letter-spacing:-.035em}
@media(max-width:760px){.block-container{padding:4.5rem 1rem 2rem}.pm-header{flex-direction:column;align-items:flex-start}.pm-tags{max-width:100%;justify-content:flex-start}.pm-title{font-size:27px}}
</style>
"""
st.markdown(CSS,unsafe_allow_html=True)
BASE=os.getenv("PREDICTMAINT_API","http://127.0.0.1:8010").rstrip("/")
COLORS={"Normal":"#138B79","Watch":"#E1A23B","Critical":"#D05260"}
STATUS={"Normal":"Normal","Watch":"Vigilance","Critical":"Critique"}
PALETTE=["#087F83","#7598B9","#DAAA58","#8375AD","#D05260","#3F617C","#6B9A8D"]
LABELS={"linear":"Régression linéaire","random_forest":"Random Forest","xgboost":"XGBoost","lstm":"LSTM","gru":"GRU","cnn":"CNN 1D","transformer":"Transformer"}
PAGES=["Pilotage du parc","Analyse moteur","Benchmark ML / DL","Explicabilité SHAP","Historique"]
PAGE_CONTEXT={
    "Pilotage du parc":"État estimé du parc et priorités d’intervention selon la durée de vie restante.",
    "Analyse moteur":"Suivi des mesures, trajectoire RUL et détection des comportements atypiques.",
    "Benchmark ML / DL":"Comparaison indépendante des modèles et de leurs erreurs de prédiction.",
    "Explicabilité SHAP":"Contributions des variables à la prédiction des modèles à arbres.",
    "Historique":"Retrouver et exporter les instantanés enregistrés localement."
}

def html(s): st.markdown(s,unsafe_allow_html=True)
def safe(v): return escape(str(v),quote=True)
def name(m): return LABELS.get(m,m)
def req(path,body=None):
    with requests.Session() as session:
        session.trust_env=False
        r=session.get(BASE+path,timeout=180) if body is None else session.post(BASE+path,json=body,timeout=180)
    if not r.ok: raise ValueError(f"API {r.status_code}: {r.text[:600]}")
    return r.json()

@st.cache_data(ttl=180,show_spinner=False)
def get_sample(base):
    return pd.DataFrame(req("/sample"))
@st.cache_data(ttl=180,show_spinner="Calcul des prédictions…")
def predict_csv(csv,model,warning,critical,timeline,base):
    df=pd.read_csv(io.StringIO(csv))
    return pd.DataFrame(req("/predict",dict(rows=df.to_dict("records"),model=model,warning=warning,critical=critical,timeline=timeline))["predictions"])

def panel(title,desc=""):
    html(f'<div class="pm-panel-title">{safe(title)}</div>'+ (f'<div class="pm-panel-desc">{safe(desc)}</div>' if desc else ""))
def section(title):
    html(f'<div class="pm-subsection">{safe(title)}</div>')

def kpi(label,value,kind,foot,accent=""):
    with st.container(border=True):
        html(f'<div class="pm-kpi"><span class="pm-kpi-type">{safe(kind)}</span><span class="pm-kpi-icon {safe(accent)}" aria-hidden="true">{safe({"Parc":"Σ","RUL":"↗","Priorité":"!","Anomalies":"≈","Validation":"✓","Test":"◆","Situation":"!"}.get(kind,"•"))}</span></div>')
        st.metric(label,value)
        html(f'<div class="pm-kpi-foot">{safe(foot)}</div>')

def header(page,subset,names,model,source):
    html(f"""<div class="pm-header"><div>
    <div class="pm-title">{safe(page)}</div><div class="pm-context">{safe(PAGE_CONTEXT[page])}</div></div>
    <div class="pm-tags"><span class="pm-tag pm-tag-live"><i class="pm-dot"></i>API connectée</span><span class="pm-tag">{safe(subset)} · {len(names)} modèles</span><span class="pm-tag">{safe(name(model))}</span></div></div>""")

def chart(fig,height=325,xgrid=False,ygrid=True):
    fig.update_layout(template="plotly_white",height=height,
        paper_bgcolor="#FFFFFF",plot_bgcolor="#FFFFFF",
        margin=dict(l=12,r=18,t=16,b=22),font=dict(color="#314D60",family="Arial",size=12),
        legend=dict(orientation="h",yanchor="bottom",y=1.01,xanchor="left",x=0,font=dict(size=11)),
        legend_title_text="",hoverlabel=dict(bgcolor="#142638",font_color="#FFFFFF",bordercolor="#142638"))
    fig.update_xaxes(showgrid=xgrid,gridcolor="#E8EEF2",zeroline=False,automargin=True,title_font=dict(size=11))
    fig.update_yaxes(showgrid=ygrid,gridcolor="#E8EEF2",zeroline=False,automargin=True,title_font=dict(size=11))
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"],"responsive":True})

def human_table(frame):
    df=frame.copy()
    if "status" in df:df["status"]=df.status.map(STATUS).fillna(df.status)
    return df.rename(columns={"engine_id":"Moteur","cycle":"Cycle","rul":"RUL estimée (cycles)","status":"État","anomaly":"Anomalie","anomaly_score":"Score d’anomalie"})

def fleet_table(frame):
    st.dataframe(human_table(frame),hide_index=True,width="stretch",height=min(425,75+35*len(frame)),
                 column_config={"Moteur":st.column_config.NumberColumn(format="%d"),
                                "RUL estimée (cycles)":st.column_config.NumberColumn(format="%.2f"),
                                "Score d’anomalie":st.column_config.NumberColumn(format="%.4f")})

def export(rows,model,subset,source,warning,critical,key):
    a,b=st.columns(2)
    a.download_button("Télécharger CSV",pd.DataFrame(rows).to_csv(index=False),"predictmaint_predictions.csv","text/csv",key=key+"csv",width="stretch")
    b.download_button("Rapport PDF",report_pdf(rows,model,subset,source,warning,critical),"predictmaint_rapport.pdf","application/pdf",key=key+"pdf",width="stretch")

with st.sidebar:
    html('<div class="pm-brand"><div class="pm-logo">↗</div><div><div class="pm-brand-name">PredictMaint AI</div><div class="pm-brand-sub">Maintenance prédictive</div></div></div>')
    html('<div class="pm-side-title">Navigation</div>')
    page=st.radio("Navigation",PAGES,label_visibility="collapsed",key="navigation")
try:
    meta=req("/models")
except (ValueError,requests.RequestException) as exc:
    st.title("PredictMaint AI")
    st.error("La passerelle API est indisponible. Vérifie les artefacts et relance les services.")
    st.code("python scripts/start_v2.py")
    st.caption(str(exc)); st.stop()
subset=meta["config"]["subset"]
names=[m["model"] for m in meta["models"]]
with st.sidebar:
    st.divider()
    html('<div class="pm-side-title">Configuration</div>')
    st.caption(f"{subset} · {meta['source']}")
    model=st.selectbox("Modèle actif",names,index=names.index(meta["best_model"]),format_func=name)
    critical=st.number_input("Seuil critique (cycles)",min_value=0,value=20,step=5)
    warning=st.number_input("Seuil de vigilance (cycles)",min_value=1,value=50,step=5)
    if critical>=warning:
        st.error("Le seuil critique doit être inférieur au seuil de vigilance."); st.stop()
    if page in ["Pilotage du parc","Analyse moteur","Explicabilité SHAP"]:
        st.divider()
        html('<div class="pm-side-title">Données</div>')
        uploaded=st.file_uploader("Importer un CSV capteurs",type=["csv"])
    else: uploaded=None
    st.divider()
    html('<div class="pm-build">V2.1 · Prototype de recherche<br>Alertes heuristiques, non certifiées.</div>')
header(page,subset,names,model,meta["source"])
if meta["quick"] or meta["source"]!="NASA C-MAPSS":
    st.warning("Exécution rapide ou synthétique : ne pas présenter ces résultats comme un benchmark final.")

try:
    if page=="Benchmark ML / DL":
        rows=[dict(model=m["model"],Modèle=name(m["model"]),Famille=m["family"],Validation=m["validation"]["rmse"],
                   Test=m["test"]["rmse"],MAE=m["test"]["mae"],R2=m["test"]["r2"],
                   NASA=m["test"]["nasa_score"],Secondes=m["fit_and_eval_seconds"],
                   Mode="Rapide" if m.get("quick") else "Standard") for m in meta["models"]]
        scores=pd.DataFrame(rows).sort_values("Validation")
        a,b,c=st.columns(3)
        with a:kpi("Modèle sélectionné",name(meta["best_model"]),"Validation","Sélection selon le RMSE validation")
        with b:kpi("Moteurs train / val",f"{meta['train_engines']} / {meta['validation_engines']}","Parc","Séparation par moteur")
        with c:kpi("Moteurs indépendants",meta["test_engines"],"Test","Jeu de test réservé")
        with st.container(border=True):
            panel("Comparaison des performances","Les budgets d’entraînement diffèrent selon les architectures.")
            metric=st.radio("Métrique",["RMSE","MAE","R²","Score NASA"],horizontal=True)
            if metric=="RMSE":
                fig=px.bar(scores,x="Modèle",y=["Validation","Test"],barmode="group",color_discrete_sequence=["#087F83","#92B0CA"],labels={"value":"RMSE (cycles)","variable":"Jeu"})
            else:
                col={"MAE":"MAE","R²":"R2","Score NASA":"NASA"}[metric]
                fig=px.bar(scores,x="Modèle",y=col,color="Famille",color_discrete_sequence=PALETTE)
            chart(fig,340)
        with st.container(border=True):
            panel("Tableau de résultats","Tri par RMSE validation — le test n’intervient pas dans la sélection.")
            table=scores.drop(columns="model").rename(columns={"Validation":"RMSE val.","Test":"RMSE test","R2":"R²","NASA":"Score NASA","Secondes":"Temps (s)"})
            st.dataframe(table,hide_index=True,width="stretch",column_config={c:st.column_config.NumberColumn(format="%.3f") for c in ("RMSE val.","RMSE test","MAE","R²","Score NASA","Temps (s)")})
            st.download_button("Télécharger le benchmark",scores.to_csv(index=False),"benchmark_global.csv","text/csv")
        predictions=pd.DataFrame(req("/benchmark"))
        section("Qualité des prédictions")
        left,right=st.columns(2)
        with left:
            with st.container(border=True):
                panel("Valeur réelle / prédite",f"{name(model)} · dernier cycle observé par moteur test")
                fig=px.scatter(predictions,x="actual_rul",y=model,hover_data=["engine_id"],labels={"actual_rul":"RUL réelle (cycles)",model:"RUL prédite (cycles)"},color_discrete_sequence=[PALETTE[0]])
                top=float(max(predictions.actual_rul.max(),predictions[model].max()))
                fig.add_shape(type="line",x0=0,y0=0,x1=top,y1=top,line=dict(color="#8194A1",dash="dash"))
                chart(fig,320,xgrid=True)
        with right:
            with st.container(border=True):
                panel("Distribution des erreurs","Prédiction − valeur réelle, en cycles")
                chart(px.histogram(predictions.assign(erreur=predictions[model]-predictions.actual_rul),x="erreur",nbins=20,color_discrete_sequence=PALETTE,labels={"erreur":"Erreur signée (cycles)"}),320)
        with st.container(border=True):
            panel("Comparaison par moteur","Confrontation des modèles avec la RUL terminale connue.")
            engine=st.selectbox("Moteur test",sorted(predictions.engine_id.unique()))
            item=predictions.loc[predictions.engine_id==engine].iloc[0]
            comparison=pd.DataFrame({"Modèle":[name(n) for n in names],"RUL prédite":[item[n] for n in names]})
            fig=px.bar(comparison,x="Modèle",y="RUL prédite",color_discrete_sequence=PALETTE)
            fig.add_hline(y=float(item.actual_rul),annotation_text=f"RUL réelle : {item.actual_rul:g}",line_dash="dash",line_color="#D05260")
            chart(fig,300)
        hist=req("/history")
        if hist:
            with st.container(border=True):
                panel("Courbe d’apprentissage","Évolution du RMSE de validation par époque.")
                chosen=st.selectbox("Architecture Deep Learning",list(hist),format_func=name)
                chart(px.line(pd.DataFrame(hist[chosen]),x="epoch",y="val_rmse",markers=True,labels={"val_rmse":"RMSE validation","epoch":"Époque"},color_discrete_sequence=PALETTE),300)
        st.stop()
    if page=="Historique":
        snapshots=req("/snapshots")
        if not snapshots:
            with st.container(border=True):
                panel("Aucune analyse enregistrée","Depuis Pilotage du parc, utilise le bouton Enregistrer l’analyse.")
                st.info("Les données capteurs brutes ne sont pas enregistrées dans cet historique.")
            st.stop()
        s=pd.DataFrame(snapshots)
        with st.container(border=True):
            panel("Analyses enregistrées",f"{len(s)} instantané(s) disponible(s) localement")
            st.dataframe(s,hide_index=True,width="stretch")
            ident=st.selectbox("Ouvrir une analyse",s.id.tolist(),format_func=lambda i:f"#{i} · {name(s.loc[s.id==i,'model'].iloc[0])} · {s.loc[s.id==i,'created'].iloc[0][:16]}")
        saved=req(f"/snapshots/{ident}")
        df=pd.DataFrame(saved["rows"])
        a,b,c=st.columns(3)
        with a:kpi("Moteurs sauvegardés",len(df),"Parc",f"Instantané #{ident}")
        with b:kpi("Modèle",name(saved["model"]),"Validation",saved["subset"])
        with c:kpi("Moteurs critiques",int((df.status=="Critical").sum()),"Priorité",f"Seuil {saved['critical']:g} cycles","pm-kpi-icon-danger")
        with st.container(border=True):
            panel("Détail de l’instantané",f"Source : {saved['source']}")
            fleet_table(df)
            export(saved["rows"],saved["model"],saved["subset"],saved["source"],saved["warning"],saved["critical"],"saved")
        st.stop()

    if uploaded:
        raw=validate(pd.read_csv(io.BytesIO(uploaded.getvalue())))
        source="CSV importé"
    else:
        raw=get_sample(BASE)
        source="Trajectoires NASA test observées" if meta["source"]=="NASA C-MAPSS" else "Trajectoires synthétiques"
    if len(raw)>50000:
        st.warning("Limite de 50 000 observations par requête. Choisis des moteurs à analyser.")
        engines=st.multiselect("Moteurs",sorted(raw.engine_id.unique()),default=sorted(raw.engine_id.unique())[:10])
        raw=raw[raw.engine_id.isin(engines)]
        if raw.empty or len(raw)>50000:
            st.info("Choisis un ensemble non vide sous la limite.");st.stop()
    obs_count=f"{len(raw):,}".replace(","," ")
    html(f'<div class="pm-source">Source : {safe(source)} · {obs_count} observations · seuils {critical} / {warning} cycles</div>')
    if page=="Pilotage du parc":
        pred=predict_csv(raw.to_csv(index=False),model,warning,critical,False,BASE)
        counts=pred.status.value_counts()
        a,b,c,d=st.columns(4)
        with a:kpi("Moteurs analysés",len(pred),"Parc",f"{subset} · {name(model)}")
        with b:kpi("RUL médiane",f"{pred.rul.median():.1f} cycles","RUL","Durée de vie restante estimée")
        with c:kpi("Moteurs critiques",int(counts.get("Critical",0)),"Priorité",f"RUL ≤ {critical} cycles","pm-kpi-icon-danger")
        with d:kpi("Anomalies détectées",int(pred.anomaly.sum()),"Anomalies","Isolation Forest","pm-kpi-icon-warn")
        left,right=st.columns([1.55,1])
        with left:
            with st.container(border=True):
                panel("Interventions prioritaires","Les 12 moteurs dont la RUL estimée est la plus faible.")
                p=pred.nsmallest(12,"rul").assign(Moteur=lambda d:d.engine_id.map(lambda v:f"M-{int(v):03d}"))
                p["État"]=p.status.map(STATUS).fillna(p.status)
                fig=px.bar(p,x="rul",y="Moteur",orientation="h",color="État",
                           color_discrete_map={STATUS[k]:v for k,v in COLORS.items()},
                           labels={"rul":"RUL (cycles)"},text=p.rul.round(1),hover_data=["cycle","anomaly"])
                fig.update_traces(textposition="outside",cliponaxis=False,marker_line_width=0)
                fig.update_yaxes(type="category",categoryorder="array",categoryarray=p.Moteur.tolist()[::-1])
                fig.update_xaxes(range=[0,max(float(p.rul.max())*1.25,1)])
                chart(fig,355,xgrid=True,ygrid=False)
        with right:
            with st.container(border=True):
                panel("Répartition du parc","Classification selon les seuils actifs.")
                dist=pd.DataFrame({"État":[STATUS[k] for k in COLORS],"Moteurs":[int(counts.get(k,0)) for k in COLORS]})
                fig=px.pie(dist,names="État",values="Moteurs",hole=.74,color="État",color_discrete_map={STATUS[k]:v for k,v in COLORS.items()})
                fig.update_traces(textinfo="percent",textposition="inside",marker=dict(line=dict(color="white",width=3)),sort=False)
                fig.add_annotation(text=f"<b>{len(pred)}</b><br><span style='font-size:11px'>moteurs</span>",x=.5,y=.5,showarrow=False,font=dict(size=25,color="#142638"))
                fig.update_layout(showlegend=False)
                chart(fig,272,ygrid=False)
                html('<div class="pm-status-strip">'+''.join(f'<div class="pm-status"><span><i style="background:{COLORS[k]}"></i>{STATUS[k]}</span><b>{int(counts.get(k,0))}</b></div>' for k in COLORS)+'</div>')
        with st.container(border=True):
            panel("Inventaire des moteurs","Filtrer les résultats ou rechercher un identifiant. Les exports incluent l’ensemble du parc analysé.")
            a,b=st.columns([2,1])
            with a: states=st.multiselect("États affichés",list(COLORS),default=list(COLORS),format_func=lambda k:STATUS[k])
            with b: query=st.text_input("Rechercher un moteur",placeholder="Ex. 82")
            view=pred[pred.status.isin(states)].sort_values("rul")
            if query.strip():
                view=view[view.engine_id.astype(str).str.contains(query.strip(),regex=False)]
            fleet_table(view)
            st.caption(f"{len(view)} moteur(s) affiché(s) sur {len(pred)}.")
            rows=pred.to_dict("records")
            x,y=st.columns([1,2])
            with x:
                if st.button("Enregistrer l’analyse",type="primary",width="stretch"):
                    saved=req("/snapshots",dict(model=model,source=source,warning=warning,critical=critical,rows=rows))
                    st.success(f"Instantané #{saved['id']} enregistré.")
            with y:export(rows,model,subset,source,warning,critical,"current")
    else:
        with st.container(border=True):
            panel("Sélection du moteur",f"{raw.engine_id.nunique()} trajectoires disponibles")
            engine=st.selectbox("Identifiant",sorted(raw.engine_id.unique()),format_func=lambda v:f"M-{int(v):03d}")
        sub=raw[raw.engine_id==engine]
        if page=="Analyse moteur":
            pred=predict_csv(sub.to_csv(index=False),model,warning,critical,True,BASE)
            last=pred.iloc[-1]
            a,b,c=st.columns(3)
            with a:kpi("RUL estimée",f"{last.rul:.1f} cycles","RUL",f"Dernier cycle : {int(last.cycle)}")
            with b:kpi("État du moteur",STATUS.get(last.status,last.status),"Situation",f"Seuils {critical} / {warning}","pm-kpi-icon-danger" if last.status=="Critical" else "pm-kpi-icon-warn" if last.status=="Watch" else "")
            with c:kpi("Anomalie","Oui" if last.anomaly else "Non","Anomalies",f"Score : {last.anomaly_score:.4f}")
            with st.container(border=True):
                panel("Trajectoire de durée de vie restante","Prédictions à partir des observations historiques.")
                fig=px.line(pred,x="cycle",y="rul",labels={"rul":"RUL prédite (cycles)"},color_discrete_sequence=PALETTE)
                fig.add_hline(y=critical,line_dash="dot",line_color=COLORS["Critical"],annotation_text="Critique")
                fig.add_hline(y=warning,line_dash="dot",line_color=COLORS["Watch"],annotation_text="Vigilance")
                chart(fig,340)
            with st.container(border=True):
                panel("Télémétrie capteurs","Mesures observées, sans normalisation visuelle.")
                sensors=st.multiselect("Capteurs", [s for s in sub if s.startswith("sensor_")],default=["sensor_2","sensor_4"])
                if sensors:chart(px.line(sub,x="cycle",y=sensors,labels={"value":"Mesure brute"},color_discrete_sequence=PALETTE),320)
            with st.container(border=True):
                panel("Détection d’anomalies","Score Isolation Forest au fil des cycles.")
                chart(px.line(pred,x="cycle",y="anomaly_score",labels={"anomaly_score":"Score d'anomalie"},color_discrete_sequence=[PALETTE[2]]),270)
            st.caption("RUL réelle non disponible pour un CSV quelconque. Le benchmark affiche les vérités terminales du test.")
        else:
            options=[m for m in names if m in ("random_forest","xgboost")]
            if not options:
                st.info("Aucun modèle à arbres disponible.");st.stop()
            with st.container(border=True):
                panel("Explication locale","Tree SHAP décompose la prédiction brute du modèle sélectionné.")
                tree=st.selectbox("Modèle expliqué",options,format_func=name)
                if st.button("Calculer les contributions",type="primary"):
                    key=(int(engine),tree,sub.to_csv(index=False))
                    st.session_state["pm_explanation"]=(key,req("/explain",dict(rows=sub.to_dict("records"),model=tree,engine_id=int(engine))))
            key=(int(engine),tree,sub.to_csv(index=False))
            stored=st.session_state.get("pm_explanation")
            if stored and stored[0]==key:
                ex=stored[1]
                a,b=st.columns(2)
                with a:kpi("RUL brute",f"{ex['raw_prediction']:.2f} cycles","RUL",name(tree))
                with b:kpi("Référence SHAP",f"{ex['base_value']:.2f} cycles","Validation","Valeur de base du modèle")
                with st.container(border=True):
                    panel("Contributions par variable","Une valeur positive augmente la prédiction brute, une valeur négative la réduit.")
                    f=pd.DataFrame(ex["features"]).sort_values("shap")
                    f["direction"]=np.where(f.shap>=0,"Augmente la RUL","Réduit la RUL")
                    chart(px.bar(f,x="shap",y="feature",orientation="h",color="direction",color_discrete_map={"Augmente la RUL":"#087F83","Réduit la RUL":"#D05260"},labels={"shap":"Contribution (cycles)","feature":"Variable"}),max(330,24*len(f)),xgrid=True,ygrid=False)
                    st.dataframe(f,hide_index=True,width="stretch")
                    st.download_button("Exporter les contributions",f.to_csv(index=False),"shap.csv","text/csv")
            st.caption("Les contributions SHAP ne sont pas des causes physiques et ne décrivent pas les réseaux neuronaux.")
except (ValueError,requests.RequestException,KeyError) as exc:
    st.error(str(exc))
