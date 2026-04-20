import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import logging
from model import PrunableLinear, SparsityCNN

logging.basicConfig(level=logging.INFO, format='%(message)s')

def get_dataloaders(batch_size=128):
    """Loads and transforms the CIFAR-10 dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader

def calculate_l1_loss(model):
    """Calculates the L1 norm of the raw sigmoid gates in PrunableLinear layers."""
    l1_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # The actual gate used is torch.sigmoid(gate_scores)
            gates = torch.sigmoid(module.gate_scores)
            l1_loss += torch.sum(torch.abs(gates))
    return l1_loss

def calculate_sparsity(model, threshold=1e-2):
    """Calculates the ratio of gates strictly falling below the activation threshold."""
    pruned_count = 0
    total_count = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                pruned_count += torch.sum(gates < threshold).item()
                total_count += gates.numel()
                
    if total_count == 0:
        return 0.0
    return pruned_count / total_count

def train_model(lmbda, epochs, device, trainloader, testloader):
    """Trains the SparsityCNN for a specific L1 lambda regularization strength."""
    logging.info(f"\n--- Training with lambda = {lmbda} ---")
    model = SparsityCNN(num_classes=10).to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # Isolate gate parameters to assign them a significantly higher learning rate.
    # This allows the L1 penalty to physically squash them to zero within just a few epochs!
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    base_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    
    optimizer = optim.Adam([
        {'params': base_params},
        {'params': gate_params, 'lr': 0.1} # 100x faster learning rate for gates
    ], lr=1e-3)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            ce_loss = criterion(outputs, labels)
            
            # Incorporate L1 Sparse Regularizer over Pruning gates
            l1_loss = calculate_l1_loss(model)
            
            total_loss = ce_loss + lmbda * l1_loss
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        # Quick evaluation metric after epoch
        sparsity = calculate_sparsity(model)
        logging.info(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss/len(trainloader):.4f} | Sparsity: {sparsity * 100:.2f}%")
        
    # Evaluate final test accuracy on held out set
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    sparsity = calculate_sparsity(model)
    
    logging.info(f"Final Results for lambda = {lmbda} | Test Accuracy: {accuracy:.2f}% | Final Sparsity: {sparsity * 100:.2f}%")
    return model, accuracy, sparsity
