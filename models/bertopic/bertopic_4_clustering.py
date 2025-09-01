import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic import BERTopic

from data_processing.custom_data_loader import prepare_data
from utils.metrics import evaluate_clusters, compute_recall_custom, write_metrics_csv


class BERTopic4Clustering(BERTopic):
    def __init__(
        self,
        *,
        file_path,
        dataset_name,
        min_cluster_size,
        min_samples,
        output_dir,
        embedding_model_name="all-MiniLM-L6-v2",
        n_neighbors=15
    ):
        super().__init__()

        # === Store meta info
        self.dataset_name = dataset_name
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.output_dir = output_dir

        # === Load dataset
        self.df_ai = prepare_data(file_path)
        self.texts = self.df_ai["text"].tolist()
        self.labels = self.df_ai["label"].tolist()

        # === Embedding model and vectors
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.embeddings = self.embedding_model.encode(self.texts, show_progress_bar=True)

        # === UMAP and HDBSCAN
        self.umap_model = UMAP(
            n_neighbors=n_neighbors,
            n_components=5,
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        self.hdbscan_model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )

        # === Topic Representation + Vectorizer
        self.representation_model = {
            "KeyBERT": KeyBERTInspired(),
            "MMR": MaximalMarginalRelevance(diversity=0.3)
        }
        self.vectorizer_model = CountVectorizer(
            ngram_range=(1, 3),
            stop_words="english",
            max_features=8000
        )
        self.ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

        # === BERTopic instance
        self.topic_model = BERTopic(
            ctfidf_model=self.ctfidf_model,
            embedding_model=self.embedding_model,
            umap_model=self.umap_model,
            hdbscan_model=self.hdbscan_model,
            vectorizer_model=self.vectorizer_model,
            representation_model=self.representation_model,
            calculate_probabilities=True,
            nr_topics=7,
            top_n_words=10,
            verbose=True
        )

        # === Fit topic model
        self.topics, self.probabilities = self.topic_model.fit_transform(self.texts, self.embeddings)
        self.doc_info = self.topic_model.get_document_info(self.texts)

        # === Cluster assignments
        self.cluster_labels = np.argmax(self.probabilities, axis=1)

        # === Evaluate performance
        self.evaluate()

    # === Evaluation
    def evaluate(self):
        acc, nmi, ari = evaluate_clusters(self.labels, self.cluster_labels)

        # For recall (must contain original text + labels)
        compute_recall_custom(
            model_name="bertopic",
            df_ai=self.df_ai,
            cluster_labels=self.cluster_labels,
            dataset_name=self.dataset_name,
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            output_dir=self.output_dir,
        )

        # Save metrics
        write_metrics_csv(
            model_name="bertopic",
            dataset_name=self.dataset_name,
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            acc=acc,
            nmi=nmi,
            ari=ari,
            output_dir=self.output_dir,
        )

        print(f"✅ BERTopic → ACC: {acc:.4f} | NMI: {nmi:.4f} | ARI: {ari:.4f}")

    # === Accessor methods
    def get_cluster_labels(self):
        return self.cluster_labels

    def get_document_info(self):
        return self.doc_info

    def get_topic_info(self):
        return self.topic_model.get_topic_info()

    def get_topic(self, topic_id, full=False):
        return self.topic_model.get_topic(topic_id, full=full)

    def visualize_barchart(self, top_n_topics=10):
        return self.topic_model.visualize_barchart(top_n_topics=top_n_topics)

    def visualize_hierarchy(self, top_n_topics=10, custom_labels=True):
        return self.topic_model.visualize_hierarchy(top_n_topics=top_n_topics, custom_labels=custom_labels)

