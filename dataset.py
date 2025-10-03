from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 数据增强和预处理
transform = transforms.Compose([
    transforms.Resize(224),  # 新增：缩放到224x224
    transforms.RandomCrop(224, padding=4),  # 随机裁剪到224x224
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
])

# 下载并加载CIFAR-10训练集和测试集
train_dataset = datasets.CIFAR10(root='E:/learnt/postgraduate/VIT/data/', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='E:/learnt/postgraduate/VIT/data/', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)