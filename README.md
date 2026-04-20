# Self-Pruning Neural Network

This is my submission for the Tredence AI Engineering technical case study. It's a PyTorch implementation of a custom neural network that automatically learns to prune its own weights dynamically during training. 

## How it works (Why L1 on Sigmoid Gates?)

Instead of manually pruning weights based on magnitude after training, I added a learnable `gate_score` parameter to every single weight in the network. During the forward pass, this score is passed through a sigmoid function to create a gate (between 0 and 1), which is then simply multiplied with the actual weight. 

To actually force the network to prune itself, I added an L1 penalty on those sigmoid outputs directly into the loss function:

`Total Loss = CrossEntropy + λ * sum(abs(sigmoid(gate_scores)))`

**Why use L1 instead of L2?** 
L2 regularization gets weaker as values get closer to zero because the gradient decays. If we used L2, the gates would just become really small but never actually hit zero. L1 regularization, on the other hand, has a constant derivative ($\pm 1$). This means it applies a constant, unyielding "pressure" that actively pushes the gate outputs all the way into zero territory, effectively cutting the connection entirely.

## Project Structure
- `model.py`: Contains the custom `PrunableLinear` layer (implemented from scratch using `F.linear` rather than wrapping `nn.Linear`) and a simple CNN for CIFAR-10.
- `train.py`: Handles the PyTorch training loop, sparsity calculations, and custom loss functions.
- `main.py`: The entry script that sweeps through different $\lambda$ values and plots the final histogram.

## Quick Start
Install the dependencies:
```bash
pip install -r requirements.txt
```

Run the experiments:
```bash
python main.py
```
*(This will automatically download CIFAR-10 if you don't have it, train the models, print the markdown table, and generate the histogram).*

## Results

I tested the network across three different penalty strengths on CIFAR-10. Notice how turning up the L1 penalty ($\lambda$) aggressively kills off the network's weights, sacrificing some accuracy for massive sparsity.

| $\lambda$ (L1 Penalty) | Test Accuracy | Sparsity (Gates < 1e-2) |
| :--- | :--- | :--- |
| `0.0001` | 55.76% | 99.81% |
| `0.001`  | 50.88% | 99.96% |
| `0.01`   | 41.00% | 100.00% |

*(Note: To make the pruning work properly within just 5 epochs for the demo, I separated the PyTorch optimizer groups in `train.py` to give the `gate_scores` a much higher learning rate than the base weights).*

## Gate Histogram

Running the script generates `gate_histogram.png` based on the trained model. I specifically set the y-axis to a logarithmic scale. Why? Because the pruning was so successful that millions of weights perfectly hit `0.0`. If I used a linear scale, that massive spike would completely eclipse the tiny clusters of surviving, active weights spread across the rest of the axis.

## Next Steps / Productionizing
Since the job description mentioned a heavy focus on backend engineering and FastAPI, my next step for a project like this would be deploying it. 

Right now in PyTorch, the sparsity is just a mask (we're just multiplying inactive weights by zero). To get actual latency and memory benefits in production, I would convert the finalized weight matrices into real sparse tensors (e.g., CSR format). Once compressed, I'd wrap the model and serve it via an async **FastAPI** endpoint. This would drastically reduce the memory footprint and speed up inference times for end-users, scaling much better than a dense model.
