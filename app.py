# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, homogeneity_score, confusion_matrix

from preprocessing import create_preprocessing_pipeline
from clustering_engine import run_clustering
from visualization import plot_2d_projection, plot_radar_chart, plot_cluster_heatmap, plot_dendrogram
from gemini_analyzer import generate_cluster_insights, generate_executive_summary, prepare_cluster_summary

st.set_page_config(page_title="AI Fraud Clustering Dashboard", layout="wide")
st.title("AI Clustering & Fraud Detection Dashboard - Vehicle Insurance")

# ====================== CHARGEMENT DES DONNÉES ======================
@st.cache_data
def load_data():
    df = pd.read_csv('data/fraud_oracle.csv')
    return df

df = load_data()

# ====================== PRÉPROCESSING ======================
@st.cache_resource
def get_preprocessor(_df):
    preprocessor, num_cols, cat_cols = create_preprocessing_pipeline(_df)
    return preprocessor, num_cols, cat_cols

preprocessor, num_cols, cat_cols = get_preprocessor(df)
st.session_state.num_cols = num_cols
st.session_state.cat_cols = cat_cols
st.session_state.preprocessor = preprocessor  # important pour noms de features

X_processed = preprocessor.fit_transform(df.drop(columns=['FraudFound_P']))

# ====================== SIDEBAR ======================
st.sidebar.header("Configuration du Clustering")

dim_method = st.sidebar.selectbox("Réduction de dimension", ["UMAP", "t-SNE", "PCA"], index=0)
n_neighbors = st.sidebar.slider("UMAP n_neighbors", 5, 50, 15)

algo = st.sidebar.selectbox("Algorithme", ["K-Means", "Gaussian Mixture", "DBSCAN", "CAH"], index=0)

params = {}
if algo in ["K-Means", "CAH"]:
    params['n_clusters'] = st.sidebar.slider("Nombre de clusters", 2, 10, 3)
    if algo == "CAH":
        params['linkage'] = st.sidebar.selectbox("Linkage", ["ward", "complete", "average"], index=0)
elif algo == "Gaussian Mixture":
    params['n_components'] = st.sidebar.slider("Composantes", 2, 10, 3)
elif algo == "DBSCAN":
    params['eps'] = st.sidebar.slider("Epsilon", 0.1, 2.0, 0.5, step=0.1)
    params['min_samples'] = st.sidebar.slider("Min samples", 5, 50, 15)

# ====================== LANCEMENT ======================
if st.sidebar.button("Lancer l'Analyse", use_container_width=True):
    with st.spinner("Réduction de dimension..."):
        if dim_method == "UMAP":
            import umap
            reducer = umap.UMAP(n_neighbors=n_neighbors, random_state=42)
        elif dim_method == "t-SNE":
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        else:
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=42)
        X_2d = reducer.fit_transform(X_processed)
        st.session_state.X_2d = X_2d
        st.session_state.reducer = reducer

    with st.spinner(f"Clustering avec {algo}..."):
        # TOUT LE CLUSTERING SE FAIT DANS L'ESPACE 2D (sauf DBSCAN qui a besoin de densité)
        X_to_cluster = X_2d if algo != "DBSCAN" else X_processed
        clustering_model, labels = run_clustering(X_to_cluster, algo, params)
        st.session_state.labels = labels
        st.session_state.model = clustering_model
        st.session_state.algo = algo

    # Métriques
    if len(set(labels)) > 1 and algo != "DBSCAN":
        silhouette_avg = silhouette_score(X_to_cluster, labels)
        db_index = davies_bouldin_score(X_to_cluster, labels)
        ch_index = calinski_harabasz_score(X_to_cluster, labels)
    else:
        silhouette_avg, db_index, ch_index = -1, -1, -1

    st.session_state.silhouette = silhouette_avg

    # ====================== AFFICHAGE RÉSULTATS ======================
    st.header("Résultats du Clustering")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Silhouette", f"{silhouette_avg:.3f}")
    col2.metric("Davies-Bouldin", f"{db_index:.3f}")
    col3.metric("Calinski-Harabasz", f"{ch_index:.0f}")
    col4.metric("Clusters trouvés", len(set(labels)) - (1 if -1 in labels else 0))

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Projection 2D", "Radar", "Heatmap", "Analyse IA", "Dendrogramme"])

    with tab1:
        fig = plot_2d_projection(X_2d, labels, df, dim_method)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = plot_radar_chart(X_processed, labels, num_cols)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fig = plot_cluster_heatmap(X_processed, labels, num_cols)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        summary = prepare_cluster_summary(df, labels, num_cols, cat_cols)
        insights = generate_cluster_insights(summary, algo, dim_method)
        st.markdown(insights)

        if st.button("Résumé Exécutif"):
            exec_summary = generate_executive_summary(summary, silhouette_avg)
            st.success(exec_summary)

    with tab5:
        st.subheader("Dendrogramme CAH (dans l'espace 2D)")
        st.info("Le dendrogramme est calculé dans l'espace UMAP/t-SNE → bien plus lisible et pertinent !")

        n_clust = params.get('n_clusters', 3) if 'params' in locals() else 3
        linkage = params.get('linkage', 'ward') if 'params' in locals() else 'ward'

        fig_dendro = plot_dendrogram(
            X_2d=st.session_state.get('X_2d'),
            labels=st.session_state.get('labels'),
            linkage_method=linkage,
            n_clusters=n_clust
        )
        
        if fig_dendro:
            st.pyplot(fig_dendro)
        else:
            st.error("Impossible de générer le dendrogramme")

    # Validation fraude
    st.sidebar.markdown("---")
    st.sidebar.subheader("Validation Fraude")
    homogeneity = homogeneity_score(df['FraudFound_P'], labels)
    st.sidebar.metric("Homogénéité (vs FraudFound_P)", f"{homogeneity:.3f}")

    cm = confusion_matrix(df['FraudFound_P'], labels)
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Cluster", y="Fraude Réelle", color="Count"),
                       title="Matrice de confusion : Clusters vs Fraude")
    st.sidebar.plotly_chart(fig_cm, use_container_width=True)