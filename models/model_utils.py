import torch
import os

def save_model(model, optimizer, epoch, loss, filename="pinn_model.pth"):
    """
    Saves the PyTorch model checkpoint.
    """
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, filepath)
    print(f"Model saved to {filepath}")

def load_model(model, optimizer, filename="pinn_model.pth"):
    """
    Loads a PyTorch model checkpoint.
    """
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if os.path.exists(filepath):
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        loss = checkpoint['loss']
        print(f"Model loaded from {filepath}, epoch {epoch}")
        return model, optimizer, epoch, loss
    else:
        print(f"No checkpoint found at {filepath}")
        return model, optimizer, 0, None
