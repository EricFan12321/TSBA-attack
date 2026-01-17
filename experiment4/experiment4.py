'''
Q1: what is the purpose of this experiment?
A1: To test how some parameters would impact our results.

Q2: What parameters should we choose?
A2: 
option 1: neighboring radius
option 2: number of neighbors
option 3: perturbation step in each iteration

-------------------------Dataset----------------------------------
Q1: What dataset do we use?
A1: Imagenet images that are correctly classified by the target model.

-------------------------Model----------------------------------
Q1: What model do we use?
A1: The pretrained resnet50 on imagenet

-------------------------Attack-----------------------------------
Q1: What attack would be used?
A1: Only our linewalker attack would be used

Q2: What are the input arguments of the attack?
A2: 
(1) clean images
(2) clean labels
(3) targeted black-box model
(4) targeted or untargeted,  if 'targeted', then need the targeted labels/targeted images
(5) given query budget for each image
(6) neighboring radius in each iteration
????

Q3: What are the outputs of the attack?
A3: 
(1) adversarial images


-------------------------Results-----------------------------------
Q1: What would the result look like?
A1: 
___________________________________________
| parameter  |  success rate  |  L2 norm  |
| value1     |      *         |     *     |
| value2     |      *         |     *     |
| value3     |      *         |     *     |
___________________________________________


'''
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "CPU")
#----------------------------------------Dataset------------------------------------------------------------------
# ImageNet-------------------------------------------------------------------
batch_size = 256
transform = transforms.Compose([
    transforms.Resize(256),               # Resize to 256 on smaller edge
    transforms.CenterCrop(224),           # Crop to 224x224
    transforms.ToTensor()
])
imagenet_val_path = '/path/to/imagenet/val'  
testset = torchvision.datasets.ImageNet(
    root=imagenet_val_path,
    split='val',
    transform=transform
)
testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=4
)

# # Normalization parameters for ImageNet-----------------------------------------
mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
std = torch.tensor(std=[0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)

def normalize(imgs):
    # imgs: [N, 3, 32, 32] or [3, 32, 32], device must match model
    return (imgs - mean) / std
#----------------------------------------Model---------------------------------------------------------------------
# Resnet50 for ImageNet--------------------------------------------------
from torchvision.models import resnet50
model = resnet50(pretrained=True)
model = model.to(device)  # <-- Ensure model is on the correct device
model.eval()
fmodel = PyTorchModel(model, bounds=(0, 1))  # # Wrap with Foolbox

# Evaluate accuracy of model----------------------------------------------------
correct = 0
total = 0
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        predicted = model(normalize(images)).argmax(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
accuracy = 100 * correct / total
print(f"Test Accuracy of loaded model: {accuracy:.2f}%")

#--------------------------------------------Filter Images-------------------------------------------------------------
# Case 1: select 10 correctly classified images/each class-------------------------------------
k =10    # number of images/class
images_filtered = []
labels_filtered = []
class_counts = {i: 0 for i in range(10)}  # 10 classes for cifar

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(normalize(images))
        predicted = outputs.argmax(1)
        for img, label, pred in zip(images, labels, predicted):
            class_id = label.item()
            if pred.item() == class_id and class_counts[class_id] < k:
                images_filtered.append(img.cpu())
                labels_filtered.append(label.cpu())
                class_counts[class_id] += 1
        if all([count >= 10 for count in class_counts.values()]):
            break

images_filtered = torch.stack(images_filtered)
labels_filtered = torch.tensor(labels_filtered)
print("images_filtered shape:", images_filtered.shape)
print("labels_filtered shape:", labels_filtered.shape)

#----------------------------------------Run Attack------------------------------------------------------------
# LineWalker Attack
attack = LineWalker()
adv_lw = attack(fmodel, images, labels.to(device))




#----------------------------------------Results------------------------------------------------------------
