from torch.utils.data import DataLoader
from data_processing.custom_data_loader import SBERTTextDataset


def load_data(data_path, model_name="all-MiniLM-L6-v2", batch_size=16, shuffle=True):
    """
    Loads the text dataset using SBERTTextDataset with a specified embedding model.

    Args:
        data_path (str): Path to the CSV file containing the dataset.
        model_name (str): Name of the SentenceTransformer embedding model.
        batch_size (int): Number of samples per batch.
        shuffle (bool): Whether to shuffle the dataset.

    Returns:
        DataLoader: A PyTorch DataLoader for batch processing.
        int: The embedding size of the selected model.
    """
    # Create dataset instance with the selected embedding model
    dataset = SBERTTextDataset(data_path, model_name=model_name)

    # Create DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return dataloader, dataset.embeddings.shape[1]  # Return DataLoader and embedding size

# if __name__ == "__main__":
#     # Define file path
#     file_path = "./data/Bos_2018.csv"  # Replace with actual dataset file
#
#     # Load data
#     dataloader = load_data(file_path, batch_size=32)
#
#     # Iterate through the DataLoader
#     for batch in dataloader:
#         embeddings = batch["embedding"]
#         labels = batch["label"]
#
#         print(f"Embeddings shape: {embeddings.shape}")  # Expected: (batch_size, embedding_dim)
#         print(f"Labels shape: {labels.shape}")  # Expected: (batch_size,)
#
#         break  # Exit after processing one batch for demonstration