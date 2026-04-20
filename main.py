import torch
import matplotlib.pyplot as plt
import logging
from train import get_dataloaders, train_model
from model import PrunableLinear

logging.basicConfig(level=logging.INFO, format='%(message)s')

def get_all_gates(model):
    """Extracts all gate values from PrunableLinear layers as a 1D Python list."""
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
                all_gates.extend(gates)
    return all_gates

def run_experiment():
    # Attempting to assign optimal compute device automatically
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    # Init configurations
    batch_size = 256
    trainloader, testloader = get_dataloaders(batch_size=batch_size)
    
    # Lambda experiment list as required by task
    lambdas = [0.0001, 0.001, 0.01]
    epochs = 5  # Restricted epochs merely to ease execution time for demonstration
    
    results = []
    best_model = None
    best_sparsity = -1
    best_lambda = None
    
    for lmbda in lambdas:
        model, accuracy, sparsity = train_model(lmbda, epochs, device, trainloader, testloader)
        results.append((lmbda, accuracy, sparsity))
        
        # For demonstration purposes, define the robust model as one possessing healthy accuracy & highest sparsity
        if sparsity > best_sparsity and accuracy > 40.0:  
            best_sparsity = sparsity
            best_model = model
            best_lambda = lmbda
            
    if best_model is None:  # Incase excessive sparsity collapsed all models
        best_model = model
        best_lambda = lmbda
        
    print("\n\n" + "="*60)
    print("### EXPERIMENT RESULTS (MARKDOWN COMPATIBLE) ###")
    print("="*60)
    print("| $\\lambda$ (L1 Penalty) | Test Accuracy | Sparsity (Gates < 1e-2) |")
    print("| :--- | :--- | :--- |")
    for lmbda, acc, spar in results:
        print(f"| `{lmbda}` | {acc:.2f}% | {spar*100:.2f}% |")
    print("="*60 + "\n")
    
    logging.info(f"Generating histogram for the best model ($\\\\lambda$ = {best_lambda}) ...")
    gates = get_all_gates(best_model)
    
    plt.figure(figsize=(10, 6))
    plt.hist(gates, bins=50, color='#3498DB', edgecolor='black', alpha=0.8)
    
    # Enforcing Logarithmic Scale explicitly to illuminate the "Spike at 0" vividly
    plt.yscale('log')
    
    plt.title(f'Gate Distribution Showing Spike at 0 (Log Scale) \nBest Model Configuration: $\\lambda$ = {best_lambda}')
    plt.xlabel('Gate Value / Magnitude (Sigmoid Output)')
    plt.ylabel('Frequency Array (Log Scale)')
    plt.grid(axis='y', alpha=0.4)
    
    plot_filename = 'gate_histogram.png'
    plt.savefig(plot_filename, bbox_inches='tight', dpi=150)
    logging.info(f"Histogram successfully preserved and saved natively to: {plot_filename}")

if __name__ == '__main__':
    run_experiment()
