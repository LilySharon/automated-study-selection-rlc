# Automated Study Selection Using Representation Learning and Clustering

## Pipeline: BERTopic
We used **BERTopic** to automate study selection (or screening) for completed SLR datasets. The pipeline follows these steps:

1. **Embedding** (using SBERT)  
2. **Dimensionality reduction** (using UMAP)  
3. **Clustering** (using HDBSCAN)  
4. **Topic representation** (using c-TF-IDF)  

Clustering SLR query result sets or completed SLR datasets has traditionally been a challenge for machine learning.  
AI-enabled tools such as **ASReview** have devised strategies to handle the **class imbalance problem**—where relevant studies often make up 1% or less of thousands of retrieved records.  

Our empirical study showed that BERTopic’s pipeline, especially its **c-TF-IDF** component, can handle this class imbalance effectively. It achieved **100% recall with only two clusters** for **30 out of 32 datasets** tested.  

---

## Datasets
- [Synergy datasets](https://github.com/asreview/synergy-dataset/tree/master/datasets) 

---

## Code Structure

### Notebooks
- `nlpir_2025_paper_ass_rlc_experiments.ipynb` — run the experiments  
- `nlpir_2025_paper_ass_rlc_dm_ht.ipynb` — perform data manipulation and hypothesis testing  

### Python Modules
- `custom_data_loader.py`, `dataset.py` — process SLR datasets and create embeddings using SBERT  
- `bertopic_4_clustering.py` — main script to run the experiment  
- `metrics.py`, `dm_recall_plot.py`, `dm_hypothesis_testing.py` — perform data manipulation, generate CSV outputs for key metrics, and run hypothesis testing  

---
