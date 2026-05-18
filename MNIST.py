import torch 
import torchvision


#选择gpu还是cpu来训练
device = "cuda:0"# if torch.cuda.is_available() else "cpu"
#将图片转换成适用于网格的张量，并归一化
transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),torchvision.transforms.Normalize(mean = [0.5],std = [0.5])])

x = torch.randint(1, 100, (100, 100))

# Checking the device name:
# Should return 'cpu' by default
print(x.device)

#下载数据集
path = 'D:\\ai_learning\\materials\\MNIST'
train_Data = torchvision.datasets.MNIST(path,train = True,transform = torchvision.transforms.ToTensor(),download = True)
test_Data = torchvision.datasets.MNIST(path,train = False,transform = torchvision.transforms.ToTensor())

#构建数据集和测试集的dataloader
train_DataLoader = torch.utils.data.DataLoader(dataset = train_Data,batch_size = 64, shuffle = True)
test_DataLoader = torch.utils.data.DataLoader(dataset = test_Data,batch_size = 64, shuffle=False)

print(train_DataLoader)
#定义 LeNet-5 model
class LeNet5(torch.nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 6, kernel_size=5)#第一卷积层：输入1通道（灰度图像），输出6通道，卷积核大小为5x5
        self.pool1 = torch.nn.MaxPool2d(kernel_size=2, stride=2)#第一池化层：最大池化，池化窗口大小为2x2，步幅为2
        self.conv2 = torch.nn.Conv2d(6, 16, kernel_size=5)#第二卷积层：输入6通道，输出16通道，卷积核大小为5x5
        self.pool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)#第二池化层：最大池化，池化窗口大小为2x2，步幅为2
        self.fc1 = torch.nn.Linear(16 * 4 * 4, 120)#第一个全连接层：输入维度是16*4*4，输出维度是120
        self.fc2 = torch.nn.Linear(120, 84)#第二个全连接层：输入维度是120，输出维度是84
        self.fc3 = torch.nn.Linear(84, 10)#第三个全连接层：输入维度是84，输出维度是10，对应10个类别

    def forward(self, x):
        #前馈传播函数
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4) #展平
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

#定义损失函数
net = LeNet5()
criterion = torch.nn.CrossEntropyLoss()#交叉熵损失函数
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)#Adam优化器，学习率0.001


#训练循环
for epoch in range(5): #总共训练五轮
    running_loss = 0.0 #重置当前epoch的总共损失，以供该轮结束后计算平均损失
    for i, data in enumerate(train_DataLoader, 0):#把dataloader分批好了的数据按批分配上标签（从0开始）
        inputs, labels = data #获取输入的数据，和对应的便签
        optimizer.zero_grad() # 清空梯度

        outputs = net(inputs) #前馈
        loss = criterion(outputs, labels)#计算损失
        loss.backward()#反向传播，计算梯度
        optimizer.step()#Adam优化器根据上面计算的梯度，更新权重

        running_loss += loss.item()#累加batches的loss，以供下面计算该epoch平均loss

    print(f"Epoch{epoch + 1}, Loss:{running_loss/len(train_DataLoader)}")

print("Done.")


#测试模型
correct = 0
total = 0
with torch.no_grad():#关闭自动计算梯度
    for data in test_DataLoader:#遍历每个test_dataloader里的batch
        inputs, labels = data#分配验证集中的输入和标签
        outputs = net(inputs) #前馈
        _, predicted = torch.max(outputs.data, 1)#对于当前batch，每个图像提取概率最大的那个结果的
        total += labels.size(0)#把该batch的总数累加
        correct += (predicted == labels).sum().item()#预测与标签是同一个的话则为1，否则为0，把该batch的预测对的加起来，转换成浮点数
accuracy = 100 * correct / total#计算该test_dataloader测试集的总体的准确率
print(f"Accuracy on the test set: {accuracy}%")