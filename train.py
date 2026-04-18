import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from model import PrunableNet
from utils import sparsity_loss, calculate_sparsity

# Use Apple GPU (M1/M2) if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# Dataset (CIFAR-10)
transform = transforms.Compose([
    transforms.ToTensor(),
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True
)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=128, shuffle=False
)

# Model
model = PrunableNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 🔁 IMPORTANT: change this later for experiments
lambda_sparse = 1e-1

# Training loop
for epoch in range(15):
    model.train()
    total_loss = 0
    
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        cls_loss = criterion(outputs, labels)
        sp_loss = sparsity_loss(model)
        
        loss = cls_loss + lambda_sparse * sp_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# Evaluation
def test_accuracy():
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total

accuracy = test_accuracy()
sparsity = calculate_sparsity(model)

print(f"\nFinal Test Accuracy: {accuracy:.2f}%")
print(f"Sparsity: {sparsity:.2f}%")