import matplotlib.pyplot as plt
import os

def plot_loss(loss_history, filename="loss_curve.png"):
    """
    Plots and saves the training loss curve.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, label='Total Loss')
    plt.yscale('log')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('PINN Training Convergence')
    plt.legend()
    plt.grid(True)
    
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    plt.savefig(filepath)
    plt.close()
    print(f"Loss curve saved to {filepath}")
