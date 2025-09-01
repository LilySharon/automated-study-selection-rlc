import torch
from torch.utils.data import Dataset
import pandas as pd
from sentence_transformers import SentenceTransformer


def prepare_data(file_path):
    df_raw = pd.read_csv(file_path)
    dataset = df_raw.copy()

    # Handle missing values
    dataset["label_included"] = dataset["label_included"].fillna(0)  # Fill missing labels with 0
    dataset["abstract"] = dataset["abstract"].fillna("")  # Replace NaN in abstract with empty string

    # Ensure text columns are strings and concatenate them
    dataset[["title", "abstract"]] = dataset[["title", "abstract"]].astype(str)
    dataset["text"] = dataset["title"] + " " + dataset["abstract"]

    # Rename column
    dataset = dataset.rename(columns={"label_included": "label"})

    return dataset[["title", "abstract", "text", "label"]]


class SBERTTextDataset(Dataset):
    def __init__(self, file_path, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Args:
            file_path (str): Path to the dataset CSV file.
            model_name (str): Name of the SBERT model.
        """
        # Detect available device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load dataset using prepare_data()
        self.data = prepare_data(file_path)

        # Load SBERT model
        self.model = SentenceTransformer(model_name)

        # Compute SBERT embeddings
        texts = self.data["text"].tolist()
        self.embeddings = self.model.encode(texts, convert_to_tensor=True)

        # Convert labels to tensors
        self.labels = torch.tensor(self.data["label"].tolist(), dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Return a dictionary with all relevant fields.
        """
        return {
            "title": self.data["title"].iloc[index],
            "text": self.data["text"].iloc[index],
            "embedding": self.embeddings[index],
            "label": self.labels[index],
        }

#======
# import torch
# from torch.utils.data import Dataset
# import pandas as pd
# from sentence_transformers import SentenceTransformer
#
# def prepare_data(file_path):
#     df_raw = pd.read_csv(file_path)
#     dataset = df_raw.copy()
#
#     # Handle missing values
#     dataset["label_included"] = dataset["label_included"].fillna(0)  # Fill missing labels with 0
#     dataset["abstract"] = dataset["abstract"].fillna("")  # Replace NaN in abstract with empty string
#
#     # Ensure text columns are strings and concatenate them
#     dataset[["title", "abstract"]] = dataset[["title", "abstract"]].astype(str)
#     dataset["text"] = dataset["title"] + " " + dataset["abstract"]
#
#     # Rename column
#     dataset = dataset.rename(columns={"label_included": "label"})
#
#     # Return 'title' alongside other columns
#     return dataset[["title", "abstract", "text", "label"]]
#
#
# class SBERTTextDataset(Dataset):
#     def __init__(self, file_path, model_name="sentence-transformers/all-MiniLM-L6-v2"):
#         """
#         Args:
#             file_path (str): Path to the dataset CSV file.
#             model_name (str): Name of the SBERT model.
#         """
#         # Detect available device
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         print(f"Using device: {self.device}")
#
#         # Load dataset using prepare_data()
#         self.data = prepare_data(file_path)
#
#         # Load SBERT model
#         self.model = SentenceTransformer(model_name)
#
#         # Compute SBERT embeddings
#         texts = self.data["text"].tolist()
#         self.embeddings = self.model.encode(texts, convert_to_tensor=True)
#
#         # Convert labels to tensors
#         self.labels = torch.tensor(self.data["label"].tolist(), dtype=torch.long)
#
#     def __len__(self):
#         return len(self.data)
#
#     def __getitem__(self, index):
#         """
#         Fetch one row of data at a time.
#         """
#         title = self.data["title"].iloc[index] # Retrieve the original title
#         text = self.data["text"].iloc[index]  # Retrieve the concatenated text
#         embedding = self.embeddings[index]  # SBERT-generated embedding
#         label = self.labels[index]  # Corresponding label
#
#         # <--- Modified: Return 'title' as well
#         return {"title": title, "text": text, "embedding": embedding, "label": label}
#======

