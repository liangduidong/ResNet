from resnet import resnet18
from dataset import train_loader, test_loader
import torch
import torch.nn as nn
import torch.optim as optim
import os

def train(epoch, model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        print(f"Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {100.*correct/total:.2f}%")
    torch.save(model.state_dict(), "./resnet_cifar10.pth")
    print(f"Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f} | Acc: {100.*correct/total:.2f}%")

def test(model, test_loader, device):
    model.load_state_dict(torch.load("./resnet_cifar10.pth"))
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    print(f"Test Acc: {100.*correct/total:.2f}%")

if __name__ == "__main__":
    print("Building model...")
    # CIFAR-10有10类，需修改num_classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_model = resnet18(num_classes=10).to(device)

    if os.path.exists("./resnet_cifar10.pth"):
        resnet_model.load_state_dict(torch.load("./resnet_cifar10.pth"))
        print("Model loaded from checkpoint.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(resnet_model.parameters(), lr=2e-4)
    epochs = 5
    for epoch in range(1, epochs+1):
        train(epoch, resnet_model, train_loader, criterion, optimizer, device)
        test(resnet_model, test_loader, device)