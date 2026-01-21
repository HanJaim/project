from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import SimpleITK as sitk
import os
from glob import glob
from tqdm import tqdm
import math
from scipy.ndimage import gaussian_filter1d

def resampling(image, out_spacing=(1.0, 1.0, 1.0), interpolator = sitk.sitkLinear):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    out_size = [
        int(round(original_size[i] * (original_spacing[i] / out_spacing[i])))
        for i in range(3)
    ]
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(interpolator)
    return resample.Execute(image)

def normalization(img):
    img_np = sitk.GetArrayFromImage(img)
    
    img_np = (img_np - np.mean(img_np)) / (np.std(img_np) + 1e-8)
    np_min = float(img_np.min())
    np_max = float(img_np.max())

    img_MM = (img_np - np_min) / (np_max - np_min)

    img_sitk = sitk.GetImageFromArray(img_MM)
    img_sitk.CopyInformation(img)
   
    return img_sitk , np_min


def normalization_MM(img):
    img_np = sitk.GetArrayFromImage(img)
    
    np_min = float(img_np.min())
    np_max = float(img_np.max())

    img_MM = (img_np - np_min) / (np_max - np_min)

    img_sitk = sitk.GetImageFromArray(img_MM)
    img_sitk.CopyInformation(img)
   
    return img_sitk , np_min


def normalization_peak(img):
    t1ce_np = sitk.GetArrayFromImage(img)

    brain_like = t1ce_np > 0
    data = t1ce_np[brain_like]

    hist , bin_edges = np.histogram(data,bins=512,density=True)
    # 512를 한 이유 함수 뜻
    hist_smooth = gaussian_filter1d(hist,sigma=2)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    wm_peak_idx = np.argmax(hist_smooth)
    wm_peak = bin_centers[wm_peak_idx]

    width = wm_peak * 0.1
    lower = wm_peak - width
    upper = wm_peak + width

    ws_vals = data[(data >= lower) & (data <= upper)]
    mu_ws = ws_vals.mean()
    sigma_ws = ws_vals.std()

    t1ce_ws = (t1ce_np - mu_ws) / (sigma_ws + 1e-8)
    t1ce_min = float(t1ce_ws.min())
    t1ce_max = float(t1ce_ws.max())

    img_MM = (t1ce_ws - t1ce_min) / (t1ce_max - t1ce_min)

    img_sitk = sitk.GetImageFromArray(img_MM)
    img_sitk.CopyInformation(img)

    return img_sitk , t1ce_min

def normalization_tumer(img , mask):

    t1ce_np = sitk.GetArrayFromImage(img)
    mask_np = sitk.GetArrayFromImage(mask)

    data = t1ce_np[(mask_np == 1) & (t1ce_np > 0)] # mask 부분이 1이고 실제값이 0을 초과한 데이터만 필터링

    hist , bin_edges = np.histogram(data,bins=512,density=True)

    hist_smooth = gaussian_filter1d(hist,sigma=2)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    wm_peak_idx = np.argmax(hist_smooth)
    wm_peak = bin_centers[wm_peak_idx]

    width = wm_peak * 0.1
    lower = wm_peak - width
    upper = wm_peak + width

    ws_vals = data[(data >= lower) & (data <= upper)]
    mu_ws = ws_vals.mean()
    sigma_ws = ws_vals.std()

    t1ce_ws = (t1ce_np - mu_ws) / (sigma_ws + 1e-8)

    t1ce_min = float(t1ce_ws.min())
    t1ce_max = float(t1ce_ws.max())

    img_MM = (t1ce_ws - t1ce_min) / (t1ce_max - t1ce_min)

    img_sitk = sitk.GetImageFromArray(img_MM)
    img_sitk.CopyInformation(img)

    return img_sitk , t1ce_min

def padding(img , padding_value):
    x,y,z= img.GetSize()
    px = int((128 - (x % 128)) / 2)
    py = int((128 - (y % 128)) / 2)
    pz = int((64 - (z % 64)) / 2)

    upx = int(math.ceil((128 - (x % 128)) / 2))
    upy = int(math.ceil((128 - (y % 128)) / 2))
    upz = int(math.ceil((64 - (z % 64)) / 2))

    padding_image = sitk.ConstantPad(img,(px,py,pz),(upx,upy,upz),padding_value)

    return padding_image

mode = "peak"

T1_root = "/data1/wellness_data/project/BraTS/t1_bet"
mask_root = "/data1/wellness_data/project/BraTS/BraTS-MEN-RT-Train-v2"
save_root = f"/home/ljh/maningioma/min_max_preprocessing"

T1_file = glob(os.path.join(T1_root,"**","*_t1c.nii.gz"), recursive=True)

t1_and_mask = []

for img in T1_file:
    filename = os.path.basename(img)
    patient_number = filename.split("_t1c")[0]
    mask = glob(os.path.join(mask_root,"**",f"{patient_number}_gtv.nii.gz"), recursive=True)
    if len(mask) == 1:
        mask = mask[0]
        t1_and_mask.append({"image":img, "label":mask})
    else:
        None

for pair in tqdm(t1_and_mask):
    t1ce = pair["image"]
    mask = pair["label"]

    filename = os.path.basename(t1ce)
    patient_id = filename.split("_t1c")[0]
    save_dir = os.path.join(save_root, patient_id)
    os.makedirs(save_dir, exist_ok=True)
   
    t1ce_img = sitk.ReadImage(t1ce, sitk.sitkFloat32)
    mask_img = sitk.ReadImage(mask, sitk.sitkFloat32)

    resampling_t1ce = resampling(t1ce_img,out_spacing=(1,1,1),interpolator=sitk.sitkLinear)
    resampling_mask = resampling(mask_img,out_spacing=(1,1,1),interpolator=sitk.sitkNearestNeighbor)

    img_norm , np_min = normalization_MM(resampling_t1ce)
    # img_norm , np_min = normalization(resampling_t1ce)
    # img_norm , np_min = normalization_tumer(resampling_t1ce , resampling_mask)
    # img_norm , np_min = normalization_peak(resampling_t1ce)


    padding_t1ce = padding(img_norm, 0)
    padding_mask = padding(resampling_mask, 0)

    t1ce_save = os.path.join(save_dir,f"{patient_id}_t1c.nii.gz")
    mask_save = os.path.join(save_dir,f"{patient_id}_gtv.nii.gz")

    sitk.WriteImage(padding_t1ce,t1ce_save)
    sitk.WriteImage(padding_mask,mask_save)

print("finsh")        


    
 