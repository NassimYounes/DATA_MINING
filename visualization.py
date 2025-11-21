# visualization.py → VERSION QUI AFFICHE TOUJOURS LE DENDROGRAMME
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
import streamlit as st

# Couleurs cohérentes
CLUSTER_COLORS = px.colors.qualitative.Set2

def plot_2d_projection(X_2d, labels, original_df, method):
    df_viz = pd.DataFrame({
        'Dim1': X_2d[:, 0], 'Dim2': X_2d[:, 1],
        'Cluster': [f'C{l}' if l != -1 else 'Bruit' for l in labels],
        'Fraude': original_df['FraudFound_P'].map({0: 'Non', 1: 'Oui'}),
        'Age': original_df['Age'],
        'Make': original_df['Make'],
        'VehiclePrice': original_df.get('VehiclePrice', 'N/A')
    })
    fig = px.scatter(df_viz, x='Dim1', y='Dim2', color='Cluster', symbol='Fraude',
                     hover_data=['Age', 'Make', 'VehiclePrice'],
                     title=f"Projection {method} – Clusters & Fraude",
                     color_discrete_sequence=CLUSTER_COLORS)
    fig.update_layout(height=700, legend_title_text="Légende")
    return fig


def plot_radar_chart(X_processed, labels, num_cols, max_features=9):
    if hasattr(X_processed, "toarray"):
        X = X_processed.toarray()
    else:
        X = X_processed

    # Récupérer les vrais noms de features
    try:
        feature_names = st.session_state.preprocessor.get_feature_names_out()
    except:
        feature_names = [f"f{i}" for i in range(X.shape[1])]

    df = pd.DataFrame(X, columns=feature_names)
    df['Cluster'] = labels
    means = df.groupby('Cluster').mean()

    # Top features discriminantes
    var = means.var()
    top_feats = var.nlargest(max_features).index.tolist()
    scaled = MinMaxScaler().fit_transform(means[top_feats])
    scaled_df = pd.DataFrame(scaled, columns=top_feats, index=means.index)

    fig = go.Figure()
    for i, cluster in enumerate(scaled_df.index):
        vals = scaled_df.loc[cluster].tolist() + [scaled_df.loc[cluster].iloc[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=top_feats + [top_feats[0]],
            fill='toself', name=f'Cluster {int(cluster)}' if cluster != -1 else 'Bruit'
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1])),
        title="Top 9 features discriminantes par cluster",
        height=600
    )
    return fig


def plot_cluster_heatmap(X_processed, labels, num_cols):
    if hasattr(X_processed, "toarray"):
        X = X_processed.toarray()
    else:
        X = X_processed
    df = pd.DataFrame(X[:, :len(num_cols)], columns=num_cols)
    df['Cluster'] = labels
    means = df.groupby('Cluster').mean()
    z = (means - means.mean()) / means.std()
    fig = px.imshow(z.T, text_auto=".2f", color_continuous_scale="RdBu_r",
                    title="Z-score des variables numériques par cluster", height=600)
    return fig


# ================== DENDROGRAMME QUI MARCHE TOUJOURS ==================
def plot_dendrogram(X_2d=None, labels=None, linkage_method='ward', n_clusters=3):
    """
    Fonction autonome – marche même si appelée depuis n'importe où
    """
    if X_2d is None:
        if 'X_2d' in st.session_state:
            X_2d = st.session_state.X_2d
        else:
            st.error("Projection 2D non disponible")
            return None

    # Échantillonnage
    n = len(X_2d)
    sample_n = min(1500, n)
    idx = np.random.choice(n, sample_n, replace=False)
    X_sample = X_2d[idx]

    # Calcul linkage
    with st.spinner(f"Calcul dendrogramme ({sample_n} points, linkage={linkage_method})..."):
        Z = linkage(X_sample, method=linkage_method, optimal_ordering=True)

    # Création figure
    fig, ax = plt.subplots(figsize=(16, 8))
    plt.title(f"Dendrogramme CAH – {linkage_method.upper()} – espace 2D ({sample_n} points)", 
              fontsize=16, fontweight='bold', pad=30)
    plt.xlabel("Individus / clusters fusionnés", fontsize=12)
    plt.ylabel("Distance", fontsize=12)

    dendrogram(
        Z,
        truncate_mode='level',
        p=6,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=0,
        above_threshold_color='gray',
        ax=ax
    )

    # Ligne de coupe intelligente
    if len(Z) >= n_clusters:
        cut_height = Z[-n_clusters, 2] * 0.85
        ax.axhline(y=cut_height, color='red', linestyle='--', linewidth=2.5,
                   label=f'Coupe suggérée → ~{n_clusters} clusters')
        ax.legend()

    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    return fig  # ← IMPORTANT : on retourne fig, pas plt.gcf()