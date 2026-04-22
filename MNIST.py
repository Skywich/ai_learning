import torch 
import torchvision as tv 
from tqdm import tqdm 
import matplotlib as plt


#选择gpu还是cpu来训练
device = "cuda:0" if torch.cuda.is_avaliable() else "cpu"
#将图片转换成适用于网格的张量，并归一化
transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),torchvision.transforms.Normalize(mean = [0.5],std = [00.5])])

#下载数据集
path = 'D:\ai_learning\materials\MNIST'
trainData = torchvision.datasets.MNIST(path,train = True,transform = transform,download = True)
testData = torchvision.datasets.MNIST(path,train = False,transform = transform)

BATCH_SIZE = 256

#构建数据集和测试集的dataloader
trainDataLoader = torch.utils.data.Dataloader(dataset = trainData,batch_size = BATCH_SIZE, shuffle = True)
testDataLoader = torch.utils.dataDataLoader(dataset = testData,batch_size = BATCH_SIZE)

