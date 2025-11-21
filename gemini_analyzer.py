
import google.generativeai as genai
import json
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

def configure_gemini():
    """Charge la clé API depuis .env, secrets.toml, ou input manuel"""
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        api_key = st.secrets.get("gemini_api_key")
    
    if not api_key:
        api_key = st.sidebar.text_input(
            " Clé API Gemini", 
            type="password",
            help="Entrez votre clé API (si pas de .env ou secrets.toml)"
        )
    
    if api_key and api_key.strip() != "":
        try:
            genai.configure(api_key=api_key)
            return genai.GenerativeModel('gemini-2.5-flash')
        except Exception as e:
            st.error(f" Erreur de configuration Gemini : {e}")
            return None
    else:
        st.warning(" Clé API Gemini non configurée. L'analyse IA sera désactivée.")
        return None

def prepare_cluster_summary(df, labels, num_cols, cat_cols, target_col='FraudFound_P'):
    """Prépare un résumé statistique concis pour Gemini"""
    df['cluster'] = labels
    
    fraud_dist = df.groupby(['cluster', target_col]).size().unstack(fill_value=0)
    fraud_dist_dict = {f"Cluster {k}": v.to_dict() for k, v in fraud_dist.iterrows()}
    
    summary = {
        "n_clusters": len(set(labels)),
        "cluster_sizes": df['cluster'].value_counts().to_dict(),
        "numeric_profiles": df.groupby('cluster')[num_cols[:6]].mean().round(2).to_dict(),
        "fraud_distribution": fraud_dist_dict
    }
    return json.dumps(summary, indent=2)

def generate_cluster_insights(summary_json, algo, dim_method):
    """Génère l'interprétation IA"""
    
    model = configure_gemini()
    if model is None:
        return " **Analyse IA désactivée.** Configurez une clé API Gemini."
    
    prompt = f"""
    Tu es un Data Scientist senior expert en assurance et détection de fraude.
    
    [CONFIGURATION]
    - Algorithme : {algo}
    - Méthode de réduction : {dim_method}
    
    [RÉSULTATS STATISTIQUES]
    {summary_json}
    
    [OBJECTIF]
    1. Identifiez les caractéristiques distinctives de chaque cluster
    2. Corrélez avec la distribution de fraude (0=Non, 1=Oui)
    3. Proposez des actions business concrètes pour chaque segment
    4. Évaluez la qualité des clusters
    
    FORMAT : Markdown avec emojis, sections claires, max 300 mots.
    """
    
    try:
        with st.spinner("Analyse en cours (15-30 sec)..."):
            response = model.generate_content(prompt, request_options={"timeout": 600})
        return response.text
    except Exception as e:
        return f" **Erreur Gemini** : {e}\n\nEssayez de régénérer votre clé sur Google AI Studio."

def generate_executive_summary(summary_json, silhouette_score):
    """Génère un résumé exécutif"""
    
    model = configure_gemini()
    if model is None:
        return "Clé API Gemini requise."
    
    prompt = f"""
    Résumé exécutif pour un directeur d'assurance :
    
    - Performance : Silhouette Score = {silhouette_score:.3f}
    - Dataset : Réclamations véhicules
    - Objectif : Identifier les patterns de fraude
    
    Données :
    {summary_json[:500]}
    
    Format : 3 bullet points clés, 1 recommandation stratégique.
    """
    
    try:
        response = model.generate_content(prompt, request_options={"timeout": 600})
        return response.text
    except:
        return "❌ Impossible de générer le résumé exécutif."