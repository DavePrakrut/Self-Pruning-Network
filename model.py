import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    """
    A custom Linear layer that features self-pruning capabilities.
    Each weight has a corresponding learnable 'gate_score'.
    The gate is the sigmoid of the gate_score, which masks the weight.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()
        
    def reset_parameters(self):
        # Standard Kaiming initialization for weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate scores near 0.0 so that the sigmoid output starts at ~0.5
        # This gives them a shorter mathematical distance to travel (-4.6) to become fully pruned.
        nn.init.normal_(self.gate_scores, 0.0, 0.05)

    def forward(self, input):
        # Calculate mask using torch.sigmoid on the gate scores
        gates = torch.sigmoid(self.gate_scores)
        
        # Apply mask to weights element-wise to create sparse active weights
        masked_weight = self.weight * gates
        
        # Perform linear operation manually adhering to the constraint
        return F.linear(input, masked_weight, self.bias)

class SparsityCNN(nn.Module):
    """
    A simple yet robust Convolutional Neural Network for CIFAR-10, 
    utilizing PrunableLinear for its dense layers to demonstrate sparsity capabilities.
    """
    def __init__(self, num_classes=10):
        super(SparsityCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        # CIFAR-10 images are 32x32. After 2 MaxPool2d layers, dimensions reduce to 8x8.
        # Flattened size: 64 channels * 8 * 8 = 4096.
        self.fc1 = PrunableLinear(64 * 8 * 8, 512)
        self.fc2 = PrunableLinear(512, num_classes)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
