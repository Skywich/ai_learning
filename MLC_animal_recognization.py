import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataloader
#预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

#加载数据集
train_dataset = datasets.CIFAR10(root="./data",train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root="./data", train=Flase, donwload=True, transform=transform)


#批量加载
train_loader = DataLoader(train_dataset, batchsize=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

#定义模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        #第一层前进。输入层是32*32*3照片尺寸，第一层是500
        self.fcl = nn.Linear(32*32*3, 500)
        #每个神经元的激活函数
        self.relu = nn.ReLU()
        #第二层前进。第一层500个，第二层100个
        self.fc2 = nn.Linear(500, 100)
        #第三层前进。第二层100个，输出层10个(类别数)
        self.fc3= nn.Linear(100, 10)

    #定义前馈
    def forward(self, x):
        #展开图片到1维
        x = x.view(-1, 32*32*3)
        #第一层传递，并进行第一隐含层计算
        x = self.relu(self.fc1(x))
        #第二层传递，并进行第二隐含层计算
        x = self.relu(self.fc2(x))
        #第三层传递，并忽略输出层的激活函数softmax
        x = self.fc3(x)
        return x

mocdle = MLP()


#设置学习率，和迭代次数
learning_rate+ 0.001
epochs = 10
#损失函数:交叉熵损失函数(自带softmax故上忽略)
criterion = nn.CrossEntropyLoss()
#优化器:adam算法
optimizer = optim.Adam(model.parameters(),lr=learning_rate)


#训练
for epoch in range(epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()  #误差不累计
        outputs = model(images)#填入
        loss = criterion(outputs, labels)
        loss.backward()#反向传播误差
        optimizer.step()#用优化器更新参数

    print(f'Epoch[{epoch +1}/{epochs}], Loss: {loss.item():.4f}')


#评估
#切换到评估模式
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        outputs = model(images)
        predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        print(f"准确率:{100* correct / total}%")
