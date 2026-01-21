import os
from glob import glob
import pandas as pd
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
import SimpleITK as sitk
import cv2
from scipy.spatial.distance import euclidean
from tqdm import tqdm
import gc
import psutil
import csv
from scipy.ndimage import center_of_mass
import matplotlib
import matplotlib.pyplot as plt

# 환자별로 여러 의사중 첫번째 의사의 진단만 불러오고 전처리

matplotlib.use('Agg')

def find_ns(root):
    if root.tag.startswith("{"):
        uri = root.tag[root.tag.find("{")+1 : root.tag.find("}")]
        return {"ns": uri}
    else:
        return {}

def resample_image(image, out_spacing=(1.0, 1.0, 1.0)):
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
    resample.SetInterpolator(sitk.sitkLinear)
    return resample.Execute(image)

def parse_xml(root, origin, org_spacing, spacing, z_spacing=1.0):
    ns = find_ns(root)
    slice_data = defaultdict(list)
    malignancy_dict = {}

    sessions = root.findall('.//ns:readingSession', ns)

    first_session = sessions[0]
    sess_idx = 0

    nid_counter = 1

    for nodule in first_session.findall('ns:unblindedReadNodule', ns):
        char = nodule.find('ns:characteristics', ns)
        if char is None:
            continue
        m = char.find('ns:malignancy', ns)
        if m is None or m.text is None:
            continue

        mal_score = int(m.text)
        if mal_score == 3:
            continue 

        nid = f"n{nid_counter}"
        malignancy_dict[nid] = mal_score

        for roi in nodule.findall('ns:roi', ns):
            z = roi.find('ns:imageZposition', ns)
            if z is None:
                continue
            z_pos = float(z.text)
            z_idx = int(round((z_pos - origin[2]) / z_spacing))

            poly = []
            for edge in roi.findall('ns:edgeMap', ns):
                x = float(edge.find('ns:xCoord', ns).text)
                y = float(edge.find('ns:yCoord', ns).text)
                x_pix = round(x * org_spacing[0] / spacing[0])
                y_pix = round(y * org_spacing[1] / spacing[1])
                poly.append([x_pix, y_pix])

            if len(poly) >= 3:
                entry = {"nid": nid, "score": mal_score, "doctor": sess_idx, "polygon": poly}
                slice_data[z_idx].append(entry)

        nid_counter += 1

    return slice_data, malignancy_dict


def get_all_nodule_centers(mask_img, malignancy_dict):
    mask_array = sitk.GetArrayFromImage(mask_img)
    centers = []

    for nid, mal_score in malignancy_dict.items():
        label_val = int(nid[1:])  # "n1" → 1
        mask_l = (mask_array == label_val).astype(np.uint8)
        if np.sum(mask_l) == 0:
            continue
        cz, cy, cx = center_of_mass(mask_l)
        centers.append((int(cx), int(cy), int(cz), mal_score, label_val))
    return centers

def crop_ct(resampled_ct, center, crop_size=(96,96)):
    ct_array = sitk.GetArrayFromImage(resampled_ct).astype(np.float32)

    cx, cy, cz, mal_score, nid_val = center
    h, w = crop_size

    x1 = max(cx - w//2, 0); x2 = min(cx + w//2, ct_array.shape[2])
    y1 = max(cy - h//2, 0); y2 = min(cy + h//2, ct_array.shape[1])

    ct_crop = ct_array[:, y1:y2, x1:x2]

    pad_y = h - ct_crop.shape[1]
    pad_x = w - ct_crop.shape[2]
    if pad_y > 0 or pad_x > 0:
        ct_crop = np.pad(ct_crop, ((0,0),(pad_y//2, pad_y - pad_y//2),
                                   (pad_x//2, pad_x - pad_x//2)),
                         mode="constant", constant_values=-1000)

    ct_out = sitk.GetImageFromArray(ct_crop)
    ct_out.SetSpacing(resampled_ct.GetSpacing())
    ct_out.SetDirection(resampled_ct.GetDirection())

    origin = list(resampled_ct.GetOrigin())
    spacing = resampled_ct.GetSpacing()
    new_origin = (
        origin[0] + x1 * spacing[0],
        origin[1] + y1 * spacing[1],
        origin[2]
    )
    ct_out.SetOrigin(new_origin)

    return ct_out, mal_score, nid_val

def generate_all_crops(resampled_ct, resampled_mask,
                       malignancy_dict, crop_size=(96,96)):
    centers = get_all_nodule_centers(resampled_mask, malignancy_dict)
    crops = []
    for i, (cx, cy, cz, mal_score, nid_val) in enumerate(centers):
        ct_out, mal_score, nid_val = crop_ct(resampled_ct,
                                             (cx, cy, cz, mal_score, nid_val),
                                             crop_size)
        crops.append((ct_out, i, mal_score, nid_val))
    return crops

def windowing(image , WL = -300 , WW = 1400):
    lower = WL - WW // 2
    upper = WL + WW // 2
    windowed = np.clip(image,lower,upper)

    return windowed , lower , upper

def normalize_ct(image, WL = -300, WW = 1400):

    ct_array = sitk.GetArrayFromImage(image).astype(np.float32)
    windowed, lower, upper = windowing(ct_array, WL, WW)
    norm_array = (windowed - lower) / (upper - lower + 1e-8)
    ct_norm = sitk.GetImageFromArray(norm_array)
    ct_norm.CopyInformation(image)
    return ct_norm

def save_slices_as_npy(ct_img, mask_img, subj_id, save_root, nodule_idx, mal_score, nid_val):
    ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    mask_arr = sitk.GetArrayFromImage(mask_img).astype(np.uint8)

    ct_dir = os.path.join(save_root, "ct", subj_id)
    os.makedirs(ct_dir, exist_ok=True)

    for idx in range(ct_arr.shape[0]):
        # 해당 slice에 이 결절(nid_val)이 존재하는 경우만 저장
        if np.sum(mask_arr[idx] == nid_val) == 0:
            continue

        ct_slice = ct_arr[idx]
        ct_path = os.path.join(
            ct_dir, f"nodule{nodule_idx}_nid{nid_val}_slice_{idx:03d}_{mal_score}.npy"
        )
        ct_path_png = ct_path.replace(".npy", ".png")
        np.save(ct_path, ct_slice)
        plt.imsave(ct_path_png, ct_slice, cmap="gray")

def log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, info, status, msg=None):
    writer.writerow([subj_id, dicom_dir, num_dcm, num_xml, info, status])
    if msg and msg != "PASS":
        print(subj_id + ", " + msg)

def process(subj_id, dicom_dir, root):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(dicom_dir))
    image = reader.Execute()
    resampled = resample_image(image, out_spacing=(1.0, 1.0, 1.0))

    origin = resampled.GetOrigin()
    spacing = resampled.GetSpacing()
    org_spacing = image.GetSpacing()

    slice_data, malignancy_dict = parse_xml(root, origin, org_spacing, spacing, z_spacing=1.0)
    if not slice_data:
        return None, None, None

    mask_array = np.zeros_like(sitk.GetArrayFromImage(resampled), dtype=np.uint8)
    valid_polygon_found = False

    for z_idx, entries in slice_data.items():
        for poly in entries:
            nid = poly["nid"]
            nid_val = int(nid[1:])
            coords = np.array(poly["polygon"], dtype=np.int32)
            cv2.fillPoly(mask_array[z_idx], [coords], color=nid_val)
            valid_polygon_found = True

    if not valid_polygon_found:
        return None, None, None

    mask_img = sitk.GetImageFromArray(mask_array)
    mask_img.CopyInformation(resampled)
    return resampled, mask_img, malignancy_dict


df = pd.read_csv('/data1/wellness_data/project/lidc-idri/fixed_xml/fixed_metadata.csv')
xml_dir = "/data1/wellness_data/project/lidc-idri/fixed_xml"
xml_paths = glob(os.path.join(xml_dir, "**", "*.xml"), recursive=True)

data_root = "/data1/wellness_data/project/lidc-idri/manifest-1600709154662"
save_root = "/home/aib/preprocessing/lidc-idri_96x96_frist_doctor/"
os.makedirs(save_root, exist_ok=True)

log_path = "/home/aib/preprocessing/lidc-idri/preprocessing_log_400Windowing.csv"
os.makedirs("/home/aib/preprocessing/lidc-idri", exist_ok=True)
dict_annotation = {}
process_handle = psutil.Process(os.getpid())

with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["SubjectID", "DicomDir", "NumDCM", "NumXML", "Info", "Status"])

    for xml in tqdm(xml_paths, desc="Processing cases"):
        try:
            tree = ET.parse(xml)
            root = tree.getroot()
            ns = find_ns(root)

            element = None
            for uid in ['.//ns:SeriesInstanceUID', './/ns:SeriesInstanceUid']:
                element = root.find(uid, ns)
                if element is not None:
                    break
            if element is None:
                log_status(writer, "N/A", xml, 0, 1, "NO-ELEMENT", "SKIP", "NO Element")
                continue

            uid = element.text
            if uid not in df['Series UID'].values:
                log_status(writer, "N/A", xml, 0, 1, "NO-SERIES-UID", "SKIP", "NO Series UID")
                continue

            subj_id = df.loc[df['Series UID'] == uid, 'Subject ID'].values[0]
            dicom_dir = data_root + df.loc[df['Series UID'] == uid, 'File Location'].values[0].replace('\\', '/')[1:]
            dcm_files = glob(os.path.join(dicom_dir, "*.dcm"))
            num_dcm = len(dcm_files)
            num_xml = 1

            if num_dcm == 0:
                log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, "NO-DCM", "SKIP", "NO-DCM SKIP")
                continue
            if num_dcm < 10:
                log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, "LESS-DCM", "SKIP", "LESS-DCM SKIP")
                continue

            nodules = root.findall('.//ns:unblindedReadNodule', ns)
            if not nodules:
                log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, "NON-NODULE", "SKIP", "NON-NODULE SKIP")
                continue

            resampled, mask_img, malignancy_dict = process(
                subj_id=subj_id,
                dicom_dir=dicom_dir,
                root=root)

            if resampled is None or mask_img is None:
                log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, "NO-DATA", "SKIP", "NO-DATA SKIP")
                continue

            # 모든 결절별 crop 생성
            crops = generate_all_crops(resampled, mask_img, malignancy_dict, crop_size=(96,96))
            for ct_crop, nodule_idx, mal_score, nid_val in crops:
                ct_norm = normalize_ct(ct_crop)

                # Slice 단위 저장 (mask_img도 전달)
                save_slices_as_npy(ct_norm, mask_img, subj_id, save_root, nodule_idx, mal_score, nid_val)
                
            log_status(writer, subj_id, dicom_dir, num_dcm, num_xml, "OK", "PASS", "PASS")
            print(f"{subj_id}, PASS")

            mem_mb = process_handle.memory_info().rss / 1024 ** 2
            tqdm.write(f"[INFO] {subj_id}: Memory Usage = {mem_mb:.2f} MB")
            print(xml)
        except Exception as e:
            print(f"[ERROR] {subj_id if 'subj_id' in locals() else 'Unknown'}: {e}")
            log_status(writer, subj_id if 'subj_id' in locals() else "N/A",
                       dicom_dir if 'dicom_dir' in locals() else "N/A",
                       num_dcm if 'num_dcm' in locals() else 0,
                       1, f"ERROR-{str(e)}", "FAIL", f"FAIL {subj_id if 'subj_id' in locals() else 'Unknown'}")
            gc.collect()
