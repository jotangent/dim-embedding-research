import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.model import Model
from torch.utils.data import DataLoader

def train_fn(model, optimizer, loss_fn, train_loader, test_loader, device):
    model.train()

    ave_loss = 0.0
    
    for X, y in train_loader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        predictions = model(X)
        loss = loss_fn(predictions, y)

        ave_loss += loss.item()

        # optimize weights
        loss.backward()
        optimizer.step()

    ave_loss = ave_loss / len(train_loader)

    val_loss = 0.0
    model.eval()
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)
            predictions = model(X)
            loss_ = loss_fn(predictions, y)

            val_loss += loss_.item()

        val_loss = val_loss / len(test_loader)

    return ave_loss, val_loss