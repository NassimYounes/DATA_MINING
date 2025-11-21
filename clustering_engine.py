# clustering_engine.py
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
import streamlit as st

def run_clustering(X, algo, params):
    if algo == "K-Means":
        model = KMeans(n_clusters=params['n_clusters'], random_state=42, n_init='auto')
    elif algo == "Gaussian Mixture":
        model = GaussianMixture(n_components=params['n_components'], random_state=42)
    elif algo == "DBSCAN":
        model = DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    elif algo == "CAH":
        model = AgglomerativeClustering(n_clusters=params['n_clusters'], linkage=params['linkage'])
    else:
        model = KMeans(n_clusters=3, random_state=42, n_init='auto')

    labels = model.fit_predict(X)
    return model, labels