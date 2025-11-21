# 🚗 AI Clustering Dashboard - Vehicle Insurance Analysis

> Interactive clustering dashboard powered by AI to analyze and segment vehicle insurance claims.
---

## ✨ Features

- **5 Clustering Algorithms**: K-Means, Hierarchical (CAH), DBSCAN, OPTICS, Gaussian Mixture
- **Interactive Visualizations**: 2D projections, radar charts, heatmaps, dendrograms
- **AI-Powered Insights**: Automatic analysis using Google Gemini API
- **Performance Metrics**: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/NassimYounes/DATA_MINING
cd ai-clustering-dashboard

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Setup Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection/data) and place it in `data/fraud_oracle.csv`.



### 3. Configure Gemini API

**Get your free API key**: [Google AI Studio](https://aistudio.google.com/app/apikey)

Create a `.env` file:

```bash
GEMINI_API_KEY=your_api_key_here
```

### 4. Run

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

</sub>
</p>
