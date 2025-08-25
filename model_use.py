import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt
import random
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import safetensors.torch

class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet,self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SimpleNet()
model.load_state_dict(safetensors.torch.load_file('./model/simple.safetensors'))
model.eval()
print("模型已加载")

# 修改这一行
# 定义与训练时相同的转换
full_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

testset = datasets.MNIST(
    root='./data', 
    train=False, 
    download=False, 
    transform=full_transform # 使用与训练时相同的预处理
)

def show_random_predictions(model,dataset):
    model.eval()
    fig,axes = plt.subplots(1,5,figsize=(10,2))
    for i in range(5):
        idx = random.randint(0,len(dataset)-1)
        img_tensor,label = dataset[idx] # 这里的 img_tensor 已经是标准化后的张量 ([-1, 1])
        
        # 为了正确显示图像，需要反标准化
        # 反标准化公式：原始值 = 标准化值 * 标准差 + 均值
        img_display = img_tensor * 0.5 + 0.5 # 反标准化到 [0, 1] 范围

        with torch.no_grad():
            output = model(img_tensor.unsqueeze(0)) # 将标准化后的张量输入模型
            pred = torch.argmax(output,dim=1).item()
        axes[i].imshow(img_display.squeeze(),cmap='gray') # 显示反标准化后的图像
        axes[i].set_title(f'{pred}')
        axes[i].axis('off')
    plt.show()
print("模型预测结果：")
show_random_predictions(model,testset)