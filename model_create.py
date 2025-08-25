import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import random
from huggingface_hub import HfApi, upload_file
import safetensors.torch

#=============data prepare=============
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
    ])

trainset = torchvision.datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform
    )

trainloader = torch.utils.data.DataLoader(
    trainset, 
    batch_size=64, 
    shuffle=True
    )

testset = torchvision.datasets.MNIST(
    root='./data', 
    train=False, 
    download=False, 
    transform=transform
    )

testloader = torch.utils.data.DataLoader(
    testset, 
    batch_size=64, 
    shuffle=False
    )


#=============model define=============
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

#=============predict 5 pictrue=============
def show_random_predictions(model,dataset):
    model.eval()
    fig,axes = plt.subplots(1,5,figsize=(10,2))
    for i in range(5):
        idx = random.randint(0,len(dataset)-1)
        img,label = dataset[idx]
        with torch.no_grad():
            output = model(img.unsqueeze(0))
            pred = torch.argmax(output,dim=1).item()
        axes[i].imshow(img.squeeze(),cmap='gray')
        axes[i].set_title(f'{pred}')
        axes[i].axis('off')
    plt.show()
print("训练前预测结果：")
show_random_predictions(model,testset)

#=============model train=============
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),lr=0.01)

epochs = 3
for epoch in range(epochs):
    running_loss = 0.0
    for images,labels in trainloader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f'''Epoch {epoch+1}/{epochs}: 
              Loss: {running_loss/len(trainloader):.4f}\n''')
print("训练后预测结果：")
show_random_predictions(model,testset)

#=============model save=============
# torch.save(model.state_dict(),'./model/simple.bin')
# print("模型已保存为./model/simple.bin")
safetensors.torch.save_file(
    model.state_dict(),
    './model/simple.safetensors'
    )
print("模型已保存为./model/simple.safetensors")