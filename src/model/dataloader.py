import torch
from torch.utils.data import Dataset, DataLoader

class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        """
        texts (list): cleaned tweets
        labels (list): binary labels
        tokenizer: Tokenizer instance
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        # returns total number of samples
        return len(self.texts)

    def __getitem__(self, idx):
        # encode one tweet into padded indices
        indices = self.tokenizer.encode(self.texts[idx])
        label = self.labels[idx]
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def get_dataloader(texts, labels, tokenizer, batch_size, shuffle=True):
    """
    Creates a DataLoader from texts and labels.

    texts (list): cleaned tweets
    labels (list): binary labels
    tokenizer: Tokenizer instance
    batch_size (int): number of samples per batch
    shuffle (bool): shuffle or not

    returns: DataLoader
    """
    dataset = TweetDataset(texts, labels, tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
