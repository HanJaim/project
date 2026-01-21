import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from monai.data import Dataset, DataLoader, partition_dataset
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    RandFlipd, RandRotate90d,
    RandAffined, RandZoomd,
    RandScaleIntensityd, RandShiftIntensityd,
    RandGaussianNoised, RandCoarseDropoutd,
    ToTensord
)
from glob import glob
import pandas as pd
import random
from monai.losses import DiceCELoss
from monai.losses import DiceLoss, FocalLoss
from monai.networks.nets import UNet, AttentionUnet
from monai.metrics import DiceMetric ,MeanIoU,HausdorffDistanceMetric
import matplotlib.pyplot as plt
from tqdm import tqdm
from channel_spatial_Attention_UNet import UNet
import segmentation_models_pytorch as smp


device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

num_epochs = 100
batch_size = 16

mode = "Attention_unnet"

df = pd.read_csv("/data1/wellness_data/project/BraTS/test_files.csv")
test_patients = df["filename"].str.replace("_t1c.nii.gz", "", regex=False).tolist()

root = "/home/ljh/preprocessing/tumor_slices_wholebrain"
img_paths = glob(os.path.join(root, "**", "*_img.npy"), recursive=True)
save_dir = f"/home/ljh/maningioma/model/{mode}"
os.makedirs(save_dir, exist_ok=True)


train_data = []
test_data = []

def is_bad_slice(img, mask, thr=0.05, min_ratio=0.5):
    tumor_pixels = img[mask == 1]
    if tumor_pixels.size == 0:
        return False
    
    zero_ratio = np.mean(tumor_pixels == 0)
    mean_int = tumor_pixels.mean()

    if zero_ratio > min_ratio or mean_int < thr:
        return True
    
    return False

for img_path in img_paths:
    mask_path = img_path.replace("_img.npy", "_mask.npy")

    img = np.load(img_path)
    mask = np.load(mask_path)

    if is_bad_slice(img,mask):
        continue

    pid = os.path.basename(os.path.dirname(img_path))  # 폴더명 → 환자ID

    if pid in test_patients:
        test_data.append({"img": img_path, "mask": mask_path})
    else:
        train_data.append({"img": img_path, "mask": mask_path})

def save_result(img, mask, pred, save_path="result.png"):
    # img, mask, pred은 CPU numpy 배열 형태로 들어온다고 가정
    plt.figure(figsize=(12, 4))

    # Image
    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    # Ground Truth
    plt.subplot(1, 3, 2)
    plt.title("GT")
    plt.imshow(mask, cmap='gray')
    plt.axis('off')

    # Prediction
    plt.subplot(1, 3, 3)
    plt.title("Pred")
    plt.imshow(pred, cmap='gray')
    plt.axis('off')

    # 저장
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[Saved] {save_path}")


# train_transforms = Compose([
#     LoadImaged(keys=["img", "mask"]),
#     EnsureChannelFirstd(keys=["img", "mask"]),
#     RandFlipd(keys=["img", "mask"], prob=0.5, spatial_axis=1),
#     RandRotate90d(keys=["img", "mask"], prob=0.5, max_k=3),
#     ToTensord(keys=["img", "mask"]),
# ])

train_transforms = Compose([

    LoadImaged(keys=["img", "mask"]),
    EnsureChannelFirstd(keys=["img", "mask"]),

    
    RandFlipd(keys=["img", "mask"], prob=0.5, spatial_axis=1),

    RandRotate90d(keys=["img", "mask"], prob=0.3, max_k=1),
  

    RandAffined(
        keys=["img", "mask"],
        prob=0.3,
        rotate_range=(-0.05, 0.05),   
        scale_range=(0.05, 0.05),     
        translate_range=(5, 5),       
        padding_mode="zeros",
    ),

    RandZoomd(
        keys=["img", "mask"],
        prob=0.2,
        min_zoom=0.95,
        max_zoom=1.05,
        mode="bilinear",
    ),
 

 
    RandScaleIntensityd(
        keys=["img"],
        factors=0.05,    
        prob=0.3
    ),

    RandShiftIntensityd(
        keys=["img"],
        offsets=0.05,    
        prob=0.3
    ),

    RandGaussianNoised(
        keys=["img"],
        prob=0.1,       
        std=0.05         
    ),


    RandCoarseDropoutd(
        keys=["img"],
        holes=3,                    
        spatial_size=(16, 16),       
        prob=0.15,                  
    ),

    ToTensord(keys=["img", "mask"]),
])

val_transforms = Compose([
    LoadImaged(keys=["img", "mask"]),
    EnsureChannelFirstd(keys=["img", "mask"]),
    ToTensord(keys=["img", "mask"]),
])


test_transforms = Compose([
    LoadImaged(keys=["img", "mask"]),
    EnsureChannelFirstd(keys=["img", "mask"]),
    ToTensord(keys=["img", "mask"]),
])

train_dataset = Dataset(data=train_data, transform=train_transforms)
test_dataset = Dataset(data=test_data,transform=test_transforms)

train_loader = DataLoader(train_dataset,batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False)

# 이상 문제 없음 여기까진


#모델
# model = UNet(
#     spatial_dims=2,       # 2D 세그멘테이션
#     in_channels=1,        # CT slice 채널 수
#     out_channels=1,       # binary segmentation → mask
#     channels=(64, 128, 256, 512, 1024),
#     strides=(2, 2, 2, 2),
#     num_res_units=2,
# ).to(device)

# loss_fn = DiceCELoss(sigmoid=True)   # 모델 출력에 Sigmoid 자동 적용됨

# model = U_Net().to(device)

# model = BasicUNet(
#     spatial_dims=2,
#     in_channels=1,
#     out_channels=1,
#     features=(64, 128, 256, 512, 1024, 128),
# ).to(device)

# model = attention_gate_AttentionUNet(in_ch=1,
#                          out_ch=1,
#                          filters=[64,128,256,512],
#                          use_dual=True,
#                          use_ag=True).to(device=device)


# model = smp.UnetPlusPlus(
#     encoder_name="resnet34",
#     encoder_weights="imagenet",
#     in_channels=1,
#     classes=1
# ).to(device=device)

# model = UNet(in_ch=1, out_ch=1, filters=[64,128,256,512,1024], use_dual=True, use_ag=True).to(device=device)

model = AttentionUnet(
    spatial_dims=2,      
    in_channels=1,       
    out_channels=1,      
    channels=(64, 128, 256, 512, 1024),
    strides=(2, 2, 2, 2),
).to(device=device)

dice = DiceLoss(sigmoid=True)
focal = FocalLoss(gamma=1.5)

def loss_fn(pred, target):
    return dice(pred, target) + 0.3 * focal(pred, target)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

dice_metric = DiceMetric(include_background=False, reduction="mean")
iou_metric = MeanIoU(include_background=False, reduction="mean")
hd95_metric = HausdorffDistanceMetric(
    include_background=False, reduction="mean", percentile=95
)

best_dice = 0

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0

    num_batches = 0

    dice_metric.reset()
    iou_metric.reset()

    for batch in tqdm(train_loader):
        imgs = batch["img"].to(device)
        masks = batch["mask"].to(device)

        preds = model(imgs)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # loss 누적
        epoch_loss += loss.item()
        num_batches += 1

        # Dice 계산 (train)
        preds_bin = (torch.sigmoid(preds) > 0.5).float()

        dice_metric(y_pred=preds_bin, y=masks)
        iou_metric(y_pred=preds_bin, y=masks)

    # ---- Epoch 평균 ----
    train_loss = epoch_loss / num_batches
    train_dice = dice_metric.aggregate().item()
    train_iou  = iou_metric.aggregate().item()


    print(f"Epoch {epoch}/{num_epochs} | "
      f"Train Loss: {train_loss:.4f} | "
      f"Dice: {train_dice:.4f} | "
      f"IoU: {train_iou:.4f} | ")

    # -------------------------
    # Validation
    # -------------------------
    model.eval()
    val_loss = 0.0
    val_batches = 0
    val_dice_metric = DiceMetric(include_background=False, reduction="mean")

    dice_metric.reset()
    iou_metric.reset()
    hd95_metric.reset() 

    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["img"].to(device)
            masks = batch["mask"].to(device)

            preds = model(imgs)
            loss = loss_fn(preds, masks)

            val_loss += loss.item()
            val_batches += 1

            preds_bin = (torch.sigmoid(preds) > 0.5).float()
            dice_metric(y_pred=preds_bin, y=masks)
            iou_metric(y_pred=preds_bin, y=masks)
            hd95_metric(y_pred=preds_bin, y=masks)

    val_loss /= val_batches
    test_dice = dice_metric.aggregate().item()
    test_iou  = iou_metric.aggregate().item()
    test_hd95 = hd95_metric.aggregate().item()

    print(f"test | "
      f"Loss: {val_loss:.4f} | "
      f"Dice: {test_dice:.4f} | "
      f"IoU: {test_iou:.4f} | "
      f"HD95: {test_hd95:.2f}")

    # Best model 저장
    if test_dice > best_dice:
        best_dice = test_dice
        torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))
        print(f"🔥 Best model updated (Dice={best_dice:.4f})")
