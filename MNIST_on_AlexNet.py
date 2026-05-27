import torch 
import torchvision


#下载数据集
path = 'D:\\ai_learning\\materials\\MNIST'
train_Data = torchvision.datasets.MNIST(path,train = True,transform = torchvision.transforms.ToTensor(),download = True)
test_Data = torchvision.datasets.MNIST(path,train = False,transform = torchvision.transforms.ToTensor())

#选择gpu还是cpu来训练
device = "cuda:0"# if torch.cuda.is_available() else "cpu"
#将图片转换成适用于网格的张量，并归一化
transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),torchvision.transforms.Normalize(mean = [0.5],std = [0.5])])


#构建数据集和测试集的dataloader
train_DataLoader = torch.utils.data.DataLoader(dataset = train_Data,batch_size = 64, shuffle = True)
test_DataLoader = torch.utils.data.DataLoader(dataset = test_Data,batch_size = 64, shuffle=False)

#定义 AlexNet (simplified) model
class AlexNet(torch.nn.Module):
    def __init__(self, width_mult=1):
        super(AlexNet, self).__init__()
        self.layer1 = torch.nn.Sequential(#简化的alexnet，输入非原论文中224*224*3rgb图像，而是选用MNIST数据集的28*28*1灰度图像
            torch.nn.Conv2d(1, 32, kernel_size=3, padding=1),#32个3*3卷积核，边源像素延申1，保持大小不变
            torch.nn.MaxPool2d(kernel_size=2, stride=2),#最大池化池化核2*2,步长2 
            torch.nn.ReLU(inplace=True),
        )
        self.layer2 = torch.nn.Sequential(
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1), # 64*14*14
            torch.nn.MaxPool2d(kernel_size=2, stride=2), # 64*7*7
            torch.nn.ReLU(inplace=True),
            )

        self.layer3 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 128, kernel_size=3, padding=1), # 128*7*7
            )
        self.layer4 = torch.nn.Sequential(
            torch.nn.Conv2d(128, 256, kernel_size=3, padding=1), # 256*7*7
            )
 
        self.layer5 = torch.nn.Sequential(
            torch.nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256*7*7
            torch.nn.MaxPool2d(kernel_size=3, stride=2), # 256*3*3
            torch.nn.ReLU(inplace=True),
            )
        self.fc1 = torch.nn.Linear(256*3*3, 1024)
        self.fc2 = torch.nn.Linear(1024, 512)
        self.fc3 = torch.nn.Linear(512, 10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(-1, 256*3*3)#展平
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)123
        return x




#定义损失函数
net = AlexNet()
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