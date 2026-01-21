from monai.data import Dataset, DataLoader, partition_dataset
from monai.transforms import(
    Compose, LoadImaged, EnsureChannelFirstd,
    ScaleIntensityd, RandFlipd, RandRotate90d, ToTensord,
    RandAffined, RandGaussianNoised, RandZoomd,
)
import pandas as pd
import matplotlib, random, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm, trange
from sklearn.metrics import confusion_matrix, roc_auc_score, recall_score, f1_score
import seaborn as sns
from torchvision import transforms
from glob import glob

sys.path.append("/home/bbs/lungProject/model")
from DenseNet_Model import DenseNet201

matplotlib.use('Agg')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


#파라미터

seed = 42
learning_rate = 0.001
num_epochs = 80
weight_decay = 0.0001
batch_size = 32


# 데이터로드
def load_samples(ct_root):
    all_paths = glob(os.path.join(ct_root, "**", "*.npy"), recursive=True)
    samples = []
    for path in all_paths:
        mal_score = int(os.path.basename(path).split("_")[-1].replace(".npy", ""))
        if mal_score <= 1: label = 0
        elif mal_score >= 5: label = 1
        else: continue
        samples.append((path, label))
    return samples

def split_by_patient(samples, val_ratio=0.2, seed=42):
    patient_ids = [os.path.basename(os.path.dirname(p)) for p, _ in samples]
    unique_ids = sorted(set(patient_ids))
    random.seed(seed)
    random.shuffle(unique_ids)
    n_val = int(len(unique_ids) * val_ratio)
    val_ids = set(unique_ids[:n_val])
    train_ids = set(unique_ids[n_val:])
    train_samples = [(p, l) for (p, l) in samples if os.path.basename(os.path.dirname(p)) in train_ids]
    val_samples   = [(p, l) for (p, l) in samples if os.path.basename(os.path.dirname(p)) in val_ids]
    return train_samples, val_samples

mode = "resnet"
data = "96x96"

ct_root = f"/home/aib/preprocessing/lidc-idri_96x96_frist_doctor/ct"
save_dir = f"/home/aib/model/ResNet/monai_dataset/{mode}_{data}"
os.makedirs(save_dir, exist_ok=True)

dataset = load_samples(ct_root)
train_data, val_data = split_by_patient(dataset)
train_files = [{"image":p, "label":l} for p,l in train_data]
test_files = [{"image":p, "label":l} for p,l in val_data]

train_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    RandFlipd(keys=["image"],prob=0.5, spatial_axis=1),
    RandRotate90d(keys=["image"],prob=0.3,max_k=1),
    RandAffined(
        keys=["image"],prob=0.7,
        rotate_range=[0.05,0.05],
        scale_range=[0.05,0.05],
        translate_range=[0.02,0.02],
        mode="bilinear"
    ),
    RandGaussianNoised(keys=["image"],prob=0.15,std=0.005),
    ToTensord(keys=["image"]),
])

test_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    ToTensord(keys=["image"]),
])

train_dataset = Dataset(data=train_files, transform=train_transforms)
test_dataset = Dataset(data=test_files,transform=test_transforms)

train_loader = DataLoader(train_dataset,batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False)
# 모델 설정
class ChannelAttention(nn.Module):
    def __init__(self,in_channel,redution_ratio=16):
        super().__init__()
        self.mlp= nn.Sequential(
            nn.Linear(in_channel, in_channel//redution_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channel//redution_ratio,in_channel,bias=False),
            nn.Sigmoid()
        )
    
    def forward(self,x):
        b,c,h,w = x.size()

        avg_pool = F.adaptive_avg_pool2d(x,1).view(b,c)
        max_pool = F.adaptive_max_pool2d(x,1).view(b,c)

        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)
        out = torch.sigmoid(avg_out + max_out).unsqueeze(2).unsqueeze(3)

        return x*out

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        padding = kernel_size//2
        self.conv = nn.Conv2d(2,1, kernel_size=kernel_size,padding=padding,bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        avg_out = torch.mean(x,dim=1,keepdim=True)
        max_out = torch.max(x,dim=1,keepdim=True)[0]
        combined = torch.cat([avg_out,max_out],dim=1)
        return x*self.sigmoid(self.conv(combined))
    
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16,kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels,reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self,x):
        out = self.channel_attention(x)
        out = self.spatial_attention(out)
        return out
    
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                  stride=stride, bias=False)
            self.bn_proj = nn.BatchNorm2d(out_channels)
        else:
            self.proj = None

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.proj is not None:
            identity = self.bn_proj(self.proj(x))

        out += identity
        out = self.relu(out)
        return out
    
class ResNetSmall(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv = nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.block1_1 = BasicBlock(64, 64, stride=2)
        self.block1_2 = BasicBlock(64, 64, stride=1)
        self.cbam1 = CBAM(in_channels=64,reduction=16,kernel_size=7)

        self.block2_1 = BasicBlock(64, 128, stride=2)
        self.block2_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.block2_2 = BasicBlock(128, 128, stride=1)
        self.cbam2 = CBAM(in_channels=128,reduction=16,kernel_size=7)

        self.block3_1 = BasicBlock(128, 256, stride=2)
        self.block3_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.block3_2 = BasicBlock(256, 256, stride=1)
        self.cbam3 = CBAM(in_channels=256,reduction=16,kernel_size=7)
        
        self.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        x = self.block1_1(x)
        x = self.block1_2(x)
        x = self.cbam1(x)

        x = self.block2_1(x)
        x = self.block2_2(x)
        x = self.cbam2(x)

        x = self.block3_1(x)
        x = self.block3_2(x)
        x = self.cbam3(x)
        
        x = self.maxpool2(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    
model = ResNetSmall().to(device)

# 4. Loss & optimizer
labels_all = [l for _, l in dataset]
num_pos = sum(1 for l in labels_all if l == 1)
num_neg = sum(1 for l in labels_all if l == 0)
weight_for_classes = torch.tensor([1.0, num_neg / num_pos], dtype=torch.float32).to(device)
print(f"Class count → Benign(0): {num_neg}, Malignant(1): {num_pos}, Weight = {num_neg / num_pos:.2f}")

criterion = nn.CrossEntropyLoss(weight=weight_for_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
# 5. 학습

train_loss_list = []
train_acc_list = []
test_loss_list = []
test_acc_list = []

test_auc_list = []
test_recall_list = []
test_f1_list = []

total_step = len(train_loader)
best_acc = 0.0 
metrics_records = []

for epoch in trange(num_epochs, desc="Epoch loading"):
    correct = 0
    total = 0
    epoch_loss = 0
    
    model.train()
    for batch_data in tqdm(train_loader, desc="train loading"):
        # 🔹 MONAI Dataset은 dict 반환 → 키로 접근해야 함
        images = batch_data["image"].to(device)
        labels = batch_data["label"]
        if not torch.is_tensor(labels):
            labels = torch.tensor(labels, dtype=torch.long)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()

    train_loss = epoch_loss / total
    train_acc = (correct / total) * 100
    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    print(f'Epoch [{epoch+1}/{num_epochs}] Done, Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.2f}')

    # ==========================
    # 🔹 Evaluation
    # ==========================
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc="Test loading"):
            images = batch_data["image"].to(device)
            labels = batch_data["label"]
            if not torch.is_tensor(labels):
                labels = torch.tensor(labels, dtype=torch.long)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            probs = F.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            labels_np = labels.detach().cpu().numpy()

            y_true.extend(labels_np)
            y_pred.extend(preds)
            y_prob.extend(probs)

            total += labels.size(0)
            correct += (preds == labels_np).sum().item()

    avg_test_loss = test_loss / len(test_loader)
    test_acc = (correct / total) * 100
    test_loss_list.append(avg_test_loss)
    test_acc_list.append(test_acc)
    
    test_auc = roc_auc_score(y_true, y_prob)
    test_recall = recall_score(y_true, y_pred, zero_division=0)
    test_f1 = f1_score(y_true, y_pred, zero_division=0)
    
    test_auc_list.append(test_auc)
    test_recall_list.append(test_recall)
    test_f1_list.append(test_f1)

    metrics_records.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "test_loss": avg_test_loss,
        "test_acc": test_acc,
        "test_auc": test_auc,
        "test_recall": test_recall,
        "test_f1": test_f1
    })
    print(f'Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_acc:.4f}, Test AUC : {test_auc:.4f}, Test F1 : {test_f1:.4f}')

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"Best Model Confusion Matrix (Epoch {epoch+1})")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "best_confmat.png"), dpi=200)
        plt.close()

        print(f"✅ Best model saved! (Acc: {best_acc:.4f}) and Confusion Matrix updated.")


plt.figure(figsize=(10, 6))
x_epochs = list(range(1, num_epochs + 1))

plt.subplot(2, 1, 1)
plt.plot(x_epochs, train_loss_list, label='Training Loss', color='tab:blue')
plt.plot(x_epochs, test_loss_list, label='Testing Loss', color='tab:red')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Testing Loss')
plt.legend()
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(x_epochs, train_acc_list, label='Training Accuracy', color='tab:blue')
plt.plot(x_epochs, test_acc_list, label='Testing Accuracy', color='tab:red')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Training vs Testing Accuracy')
plt.legend()
plt.grid()

plt.tight_layout()
save_path = os.path.join(save_dir, "training_testing_curves_combined.png")
plt.savefig(save_path, dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(x_epochs, test_auc_list, label='AUC', color='tab:blue')
plt.plot(x_epochs, test_recall_list, label='Recall', color='tab:red')
plt.plot(x_epochs, test_f1_list, label='F1-score', color='tab:green')
plt.xlabel('Epochs')
plt.ylabel('Score')
plt.title('Validation Metrics per Epoch')
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "validation_metrics_curve.png"), dpi=300)
plt.close()

metrics_df = pd.DataFrame({
    "epoch": list(range(1, num_epochs + 1)),
    "train_loss": train_loss_list,
    "train_acc": train_acc_list,
    "test_loss": test_loss_list,
    "test_acc": test_acc_list,
    "test_auc": test_auc_list,
    "test_recall": test_recall_list,
    "test_f1": test_f1_list
})

csv_path = os.path.join(save_dir, "epoch_metrics_summary.csv")
metrics_df.to_csv(csv_path, index=False)
print(f"📊 Metrics saved to: {csv_path}")