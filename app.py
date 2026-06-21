import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Configuration moderne de la page (sans émoji)
st.set_page_config(
    page_title="ShopRetain CRM",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS sur-mesure pour un design épuré, professionnel et corporate
st.markdown("""
<style>
    /* Polices de caractères et arrière-plan global */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Personnalisation de la Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0F172A; /* Slate 900 */
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] * {
        color: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] .stRadio > label {
        font-weight: 600;
        color: #94A3B8 !important;
        margin-bottom: 12px;
    }
    
    /* Cartes de métriques du Dashboard */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 24px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px -1px rgba(0, 0, 0, 0.05);
        transition: all 0.2s ease;
    }
    .metric-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 6px 0 0 0;
    }
    .metric-label {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
    }
    
    /* Conteneur de jauge du score de risque client */
    .gauge-container {
        text-align: center;
        padding: 32px 20px;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    .gauge-score {
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1;
    }
    .gauge-label {
        font-size: 12px;
        font-weight: 500;
        color: #64748B;
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Badges de risque épurés */
    .risk-badge {
        display: inline-block;
        padding: 4px 16px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 14px;
        color: #FFFFFF;
    }
    
    /* Encadré d'actions correctives */
    .action-box {
        padding: 16px 20px;
        border-radius: 6px;
        border: 1px solid;
        margin-top: 12px;
        font-size: 14px;
        font-weight: 500;
        line-height: 1.5;
    }
    
    /* Ligne de tableau de profil client */
    .profile-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #F1F5F9;
        font-size: 14px;
    }
    
    /* Badges d'état (OUI / NON) dans les fiches */
    .status-badge-yes {
        background-color: #FEE2E2;
        color: #EF4444;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
    }
    .status-badge-no {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model    = joblib.load("model/modele_churn_xgb.joblib")
    features = joblib.load("model/model_features.joblib")
    scaler   = joblib.load("model/scaler.joblib")
    return model, features, scaler


@st.cache_data
def load_and_score_data():
    model, features, scaler = load_model()

    df = pd.read_excel("data/E_Commerce_Dataset.xlsx", sheet_name="E Comm")

    NUM_COLS = ['Tenure','CityTier','WarehouseToHome','HourSpendOnApp',
                'NumberOfDeviceRegistered','SatisfactionScore','NumberOfAddress',
                'Complain','OrderAmountHikeFromlastYear','CouponUsed',
                'OrderCount','DaySinceLastOrder','CashbackAmount']
    CAT_COLS = ['PreferredLoginDevice','PreferredPaymentMode','Gender',
                'PreferedOrderCat','MaritalStatus']

    for col in NUM_COLS:
        df[col] = df[col].fillna(df[col].median())
    for col in CAT_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])

    df_scaled = df.copy()
    df_scaled[NUM_COLS] = scaler.transform(df[NUM_COLS])

    df_ohe = pd.get_dummies(
        df_scaled[NUM_COLS + CAT_COLS],
        columns=CAT_COLS,
        drop_first=True
    )

    for col in features:
        if col not in df_ohe.columns:
            df_ohe[col] = 0
    X = df_ohe[features]

    scores            = model.predict_proba(X)[:, 1]
    df["Score_Churn"] = np.round(scores, 3)

    def get_niveau(s):
        if s >= 0.75: return "Critique"
        if s >= 0.50: return "Élevé"
        if s >= 0.25: return "Modéré"
        return "Faible"

    def get_action(s):
        if s >= 0.75: return "Appel commercial immédiat + offre spéciale de 20%"
        if s >= 0.50: return "Email ciblé + bon de réduction de 10%"
        if s >= 0.25: return "Newsletter thématique personnalisée + attribution de points de fidélité"
        return "Traitement relationnel standard (aucune action proactive requise)"

    df["Niveau_Risque"] = df["Score_Churn"].apply(get_niveau)
    df["Action_CRM"]    = df["Score_Churn"].apply(get_action)

    return df


# Palette de couleurs corporatives et professionnelles
COLORS = {
    "Critique": "#DC2626", # Red 600
    "Élevé":    "#EA580C", # Orange 600
    "Modéré":   "#D97706", # Amber 600
    "Faible":   "#059669", # Emerald 600
}

ACTION_STYLES = {
    "Critique": {"bg": "#FEF2F2", "border": "#FCA5A5", "text": "#991B1B"},
    "Élevé":    {"bg": "#FFF7ED", "border": "#FDBA74", "text": "#9A3412"},
    "Modéré":   {"bg": "#FEFCE8", "border": "#FDE68A", "text": "#854D0E"},
    "Faible":   {"bg": "#F0FDF4", "border": "#86EFAC", "text": "#166534"},
}

df = load_and_score_data()


with st.sidebar:
    st.markdown("<h3 style='margin-bottom:0;'>ShopRetain</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748B; font-size:12px; margin-top:2px;'>CRM Analytique et Augmenté</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Navigation épurée sous forme de boutons radio stylisés
    page = st.radio(
        "Navigation",
        ["Tableau de bord", "Fiche Client 360°"],
        label_visibility="collapsed"
    )
    
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748B; font-size:11px; text-transform:uppercase; letter-spacing:0.05em;'>Statut du système</p>", unsafe_allow_html=True)
    st.info("Moteur XGBoost Actif")
    
    st.markdown(f"""
    <div style='font-size: 13px; color: #94A3B8; margin-top: 10px;'>
       
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE 1 — TABLEAU DE BORD (DESIGN CORPORATE)
# ════════════════════════════════════════════════════════════
if page == "Tableau de bord":

    st.title("Tableau de bord de Rétention")
    st.caption("Vue Management — Analyse analytique et indicateurs clés de la base client")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    kpis = [
        {"label": "Taux d'attrition réel", "value": f"{df['Churn'].mean():.1%}",           "color": "#DC2626", "col": col1},
        {"label": "Alerte niveau Critique",  "value": f"{(df['Score_Churn'] >= 0.75).sum():,}", "color": "#B91C1C", "col": col2},
        {"label": "Indice de risque moyen",  "value": f"{df['Score_Churn'].mean():.1%}",      "color": "#EA580C", "col": col3},
        {"label": "Clients consolidés",    "value": f"{(df['Score_Churn'] < 0.25).sum():,}",  "color": "#059669", "col": col4},
    ]

    for kpi in kpis:
        with kpi["col"]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{kpi['label']}</div>
                <div class="metric-value" style="color:{kpi['color']};">{kpi['value']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([11, 9])

    with col_left:
        ordre    = ["Critique", "Élevé", "Modéré", "Faible"]
        counts   = df["Niveau_Risque"].value_counts()
        data_bar = pd.DataFrame({
            "Niveau": ordre,
            "Nombre de clients": [counts.get(n, 0) for n in ordre],
        })
        fig_bar = px.bar(
            data_bar, x="Nombre de clients", y="Niveau",
            orientation="h",
            color="Niveau",
            color_discrete_map=COLORS,
            category_orders={"Niveau": ordre},
            title="Distribution des niveaux de risque",
            text="Nombre de clients",
        )
        fig_bar.update_traces(textposition="outside", cliponaxis=False)
        fig_bar.update_layout(
            showlegend=False, height=320,
            margin=dict(l=0, r=40, t=50, b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", size=11, color="#475569"),
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

    with col_right:
        fig_pie = go.Figure(go.Pie(
            labels=["Clients partis (Churn)", "Clients conservés"],
            values=[df["Churn"].sum(), (df["Churn"] == 0).sum()],
            hole=0.6,
            marker_colors=["#EF4444", "#10B981"],
            textinfo="percent",
        ))
        fig_pie.update_layout(
            title="Statut de rétention historique", height=320,
            margin=dict(l=0, r=0, t=50, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", size=11, color="#475569"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Clients prioritaires à risque d'attrition critique")

    critiques = (
        df[df["Niveau_Risque"] == "Critique"]
        .sort_values("Score_Churn", ascending=False)
        [["CustomerID","Score_Churn","SatisfactionScore",
          "Complain","DaySinceLastOrder","Action_CRM"]]
        .head(15)
        .copy()
    )
    critiques["Score_Churn"]       = critiques["Score_Churn"].apply(lambda x: f"{x:.1%}")
    critiques["Complain"]          = critiques["Complain"].apply(lambda x: "OUI" if x == 1 else "NON")
    critiques["DaySinceLastOrder"] = critiques["DaySinceLastOrder"].apply(
        lambda x: f"{int(x)} jours" if pd.notna(x) else "Inactif"
    )
    critiques.columns = ["ID Client","Score de Risque","Niveau Satisfaction",
                         "Plainte Récente","Dernière Commande","Plan d'Action Proposé"]
    
    st.dataframe(critiques, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════
# PAGE 2 — FICHE CLIENT 360° (DESIGN SANS ÉMOJI, TRÈS PRO)
# ════════════════════════════════════════════════════════════
elif page == "Fiche Client 360°":

    st.title("Analyse Client à 360°")
    st.caption("Console Conseiller Clientèle — Profil, indicateurs comportementaux et diagnostic de risque")
    st.markdown("<br>", unsafe_allow_html=True)

    col_input, col_btn = st.columns([3, 1])
    with col_input:
        client_id = st.number_input(
            "Recherche par identifiant client", min_value=50001, max_value=55630,
            value=50001, step=1, label_visibility="collapsed"
        )
    with col_btn:
        rechercher = st.button("Lancer la recherche", use_container_width=True)

    if rechercher or "last_client_id" in st.session_state:

        if rechercher:
            st.session_state["last_client_id"] = client_id

        cid    = st.session_state["last_client_id"]
        client = df[df["CustomerID"] == cid]

        if client.empty:
            st.error(f"Identifiant client {cid} inexistant dans la base de données.")
            st.stop()

        c      = client.iloc[0]
        score  = float(c["Score_Churn"])
        niveau = str(c["Niveau_Risque"])
        action = str(c["Action_CRM"])
        color  = COLORS[niveau]
        style  = ACTION_STYLES[niveau]

        st.markdown("<br>", unsafe_allow_html=True)

        col_gauge, col_action = st.columns([1, 2])

        with col_gauge:
            st.markdown(f"""
            <div class="gauge-container" style="border-color:{color};">
                <div class="gauge-score" style="color:{color};">{score:.1%}</div>
                <div class="gauge-label">Probabilité d'attrition</div>
                <div class="risk-badge" style="background:{color};">{niveau.upper()}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_action:
            st.markdown("<strong style='font-size:12px; color:#64748B; text-transform:uppercase; letter-spacing:0.05em;'>Directive commerciale recommandée (Next Best Action)</strong>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="action-box"
                 style="background:{style['bg']};
                        border-color:{style['border']};
                        color:{style['text']};">
                {action}
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.progress(score)

        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("### Vue Unifiée 360° du Client")

        col_profil, col_comportement = st.columns(2)

        def val(v, suffix=""):
            if pd.isna(v): return "Non spécifié"
            if isinstance(v, float) and v == int(v): return f"{int(v)}{suffix}"
            return f"{v}{suffix}"

        with col_profil:
            st.markdown("<p style='font-weight:600; font-size:15px; border-bottom: 2px solid #E2E8F0; padding-bottom:8px; color:#1E293B;'>Identité et Caractéristiques Démographiques</p>", unsafe_allow_html=True)
            for label, value in [
                ("Genre",              c["Gender"]),
                ("Statut matrimonial",     c["MaritalStatus"]),
                ("Canal de connexion favori", c["PreferredLoginDevice"]),
                ("Mode de paiement privilégié",   c["PreferredPaymentMode"]),
                ("Catégorie de produits favorite", c["PreferedOrderCat"]),
                ("Classification de la ville",         f"Tier {int(c['CityTier'])}"),
                ("Nombre d'appareils associés",       val(c["NumberOfDeviceRegistered"])),
                ("Nombre d'adresses enregistrées",        val(c["NumberOfAddress"])),
            ]:
                st.markdown(f"""
                <div class="profile-item">
                    <span style="color:#64748B;">{label}</span>
                    <strong style="color:#1F2937;">{value}</strong>
                </div>
                """, unsafe_allow_html=True)

        with col_comportement:
            st.markdown("<p style='font-weight:600; font-size:15px; border-bottom: 2px solid #E2E8F0; padding-bottom:8px; color:#1E293B;'>Comportement Transactionnel et Satisfaction</p>", unsafe_allow_html=True)
            
            # Représentation textuelle propre du score de satisfaction au lieu d'émojis étoiles
            satisfaction_text = f"{int(c['SatisfactionScore'])} sur 5" if pd.notna(c["SatisfactionScore"]) else "Non évalué"
            
            # Formatage propre du badge OUI / NON pour la plainte
            complain_status = '<span class="status-badge-yes">OUI</span>' if c["Complain"] == 1 else '<span class="status-badge-no">NON</span>'

            for label, value in [
                ("Ancienneté du compte",        val(c["Tenure"], " mois")),
                ("Indice de satisfaction",      satisfaction_text),
                ("Délai depuis le dernier achat", val(c["DaySinceLastOrder"], " jours")),
                ("Volume de commandes (mensuel)", val(c["OrderCount"])),
                ("Nombre de coupons utilisés",  val(c["CouponUsed"])),
                ("Montant cumulé de cashback",     f"{c['CashbackAmount']:.2f} €"),
                ("Distance logistique (km)", val(c["WarehouseToHome"], " km")),
                ("Plainte active (dernier mois)",   complain_status),
            ]:
                st.markdown(f"""
                <div class="profile-item">
                    <span style="color:#64748B;">{label}</span>
                    <strong style="color:#1F2937;">{value}</strong>
                </div>
                """, unsafe_allow_html=True)