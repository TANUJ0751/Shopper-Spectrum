![Shopper Spectrum · Streamlit · pandas · scikit-learn](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#customer-segmentation"><strong>Segments</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Shopper Spectrum

Explore two questions about an online store. Which products are similar to a selected item? Which customer group fits a particular purchase history?

## Two ways to explore the store

| Task | What you supply | What you get |
| --- | --- | --- |
| Find similar products | Part of a product name | A ranked list from the similarity matrix |
| Group a customer | Days since purchase, purchase count and spend | A numeric cluster and a separate descriptive segment |

**Why are there two labels?** K-means measures similarity in scaled feature space. The rules in [assign_segment](app.py) compare the original values with quantiles in `rfm_clusters.csv`. Two customers can share a descriptive segment while belonging to different clusters.

## Quickstart

> [!IMPORTANT]
> The CSVs use Git LFS. With Git LFS installed, run `git lfs pull` inside the checkout before starting Streamlit. A small text pointer in place of the similarity matrix will prevent the app from reading the data.

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Use only trusted copies of the saved estimator and scaler.

## Product recommendations

![Product lookup by similarity and customer clustering from scaled RFM inputs](docs/assets/readme/workflow.svg)

Choose a product and click **Recommend Products**. [app.py](app.py) resolves its name against `cleaned_data.csv`, looks up its stock code in `product_similarity.csv` and returns up to five related items after skipping the top entry. The matcher uses a similarity cutoff of `0.6` for names. A missing stock code and an unmatched name produce different messages.

## Customer segmentation

Enter recency in days, purchase frequency and total spend, then choose **Predict Cluster**.

- `scaler.pkl` transforms the inputs before `kmeans_model.pkl` predicts a cluster.
- `rfm_clusters.csv` supplies reference values for a separate rule-based segment label. The segment name and numeric cluster come from different calculations.

### How the labels are computed

```mermaid
flowchart LR
    A[Recency, frequency, spend] --> B[Saved scaler]
    B --> C[K-means]
    C --> D[Cluster ID]
    A --> E[Segment rules]
    F[(RFM reference)] --> E
    E --> G[Segment name]
    classDef stage fill:#113b47,stroke:#268472,color:#ffffff
    classDef result fill:#e0f6ec,stroke:#268472,color:#143c35
    class A,B,C,D,E,F stage
    class G result
```

The first rule assigns **High-Value** when recency is at or below its first quartile and both frequency and spend are at or above their third quartiles. Subsequent rules check for **Regular**, **At-Risk** and finally **Occasional**.

Use [main.ipynb](main.ipynb) to inspect how the retail data and artifacts were prepared. For a quick comparison, change only recency and observe both outputs.

Created by [Tanuj Jain](https://github.com/TANUJ0751).
