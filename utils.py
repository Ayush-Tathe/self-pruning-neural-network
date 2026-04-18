import torch

# L1-based sparsity loss on all gate values in the network
def sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if hasattr(module, 'gate_scores'):      # Check if this layer is prunable
            gates = torch.sigmoid(module.gate_scores)
            loss += torch.sum(gates)            # L1 penalty
    return loss


# Calculates % of gates that are near zero (pruned)
def calculate_sparsity(model, threshold=1e-2):
    total = 0
    pruned = 0
    
    for module in model.modules():
        if hasattr(module, 'gate_scores'):
            gates = torch.sigmoid(module.gate_scores)
            total += gates.numel()
            pruned += (gates < threshold).sum().item()
    
    return 100 * pruned / total