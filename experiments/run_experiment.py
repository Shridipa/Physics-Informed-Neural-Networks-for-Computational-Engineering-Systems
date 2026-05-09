import json
import os
import sys
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pinn_model import PINN
from src.dataset import generate_training_data
from src.train import train_pinn

def run_experiment(config_file):
    with open(config_file, 'r') as f:
        config = json.load(f)
        
    print(f"Running experiment: {config['experiment_name']}")
    
    (t_u, x_u, u_true), (t_f, x_f) = generate_training_data(
        config['N_u'], config['N_f'], config['L'], config['T']
    )
    
    pinn = PINN(hidden_dim=config['hidden_dim'], num_layers=config['num_layers'])
    optimizer = torch.optim.Adam(pinn.parameters(), lr=config['learning_rate'])
    
    loss_history = train_pinn(
        pinn, optimizer, t_u, x_u, u_true, t_f, x_f, 
        config['alpha'], epochs=config['epochs']
    )
    
    # Save results
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    torch.save(loss_history, os.path.join(exp_dir, f"{config['experiment_name']}_loss.pt"))
    print("Experiment completed.")

if __name__ == "__main__":
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    run_experiment(config_path)
