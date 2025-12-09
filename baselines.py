import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from rembg import remove
import torch
import os
from PIL import Image
# from sklearn.decomposition import PCA
# from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
# from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from img_prep import *


def get_kmeans_masks(
    image,
    bg_mask,
    k = 2,
    show_plot = False,
    sort_masks = True,
    return_largest_only = False,
):
    output_dir = "/data/clou785/ReID/Skink_kmeans"
    os.makedirs(output_dir, exist_ok=True)

    foreground_mask  = bg_mask.astype(dtype = bool)
    foreground_pixels = image[foreground_mask]  # Select non-background pixels
    foreground_pixels = np.float32(foreground_pixels)  # Convert to float32 for k-means

    # Apply k-means clustering
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1.0)
    ret, label, center = cv.kmeans(foreground_pixels, k, None, criteria, 20, cv.KMEANS_RANDOM_CENTERS)

    # Reshape label array back to image shape
    label_image = np.full(bg_mask.shape, -1, dtype=np.int32)
    label_image[foreground_mask] = label.flatten()

    # Generate and plot binary masks
    binary_masks = np.stack([(label_image == i).astype(np.uint8) * bg_mask for i in range(k)], axis=0)

    if sort_masks:
        mask_sizes = binary_masks.reshape(k, -1).sum(axis=1)
        sorted_indices = np.argsort(-mask_sizes)  # stable order by area, largest first
        binary_masks = binary_masks[sorted_indices]

    if return_largest_only and len(binary_masks) > 0:
        binary_masks = binary_masks[:1]

    num_masks = binary_masks.shape[0]

    if show_plot:
        plt.figure(figsize=(10, 5))
        for i in range(num_masks):
            plt.subplot(1, num_masks, i + 1)
            plt.imshow(binary_masks[i], cmap='gray')
            plt.title(f'Cluster {i}')
            plt.axis('off')
        plt.show()

    # Save each mask and the extracted pattern for that cluster
    # for i, mask in enumerate(binary_masks):
    #     mask_255 = (mask * 255).astype(np.uint8)
    #     mask_path = os.path.join(output_dir, f"kmeans_mask_{i}.png")
    #     cv.imwrite(mask_path, mask_255)

    return binary_masks



device = "cuda" if torch.cuda.is_available() else "cpu"

# image_path = 'cow_2.jpg'
# image_path = '/data/clou785/ReID/Skink_ID_Split_V3/query/1921_-1_0_Wildlife-ow05-03-00-05R.jpg'
# image = cv.resize(cv.imread(image_path), (1024, 1024), interpolation=cv.INTER_LINEAR)
# bg_rmd = remove(image)
# alpha_channel = bg_rmd[:, :, 3]
# bg_mask = (alpha_channel != 0).astype(dtype=np.uint8)

input_dir = '/data/clou785/ReID/Skink_ID_Split_V3'
output_dir = '/data/clou785/ReID/Skink_kmeans_masks'

for root, dirs, files in os.walk(input_dir):
    for dir in dirs:
        os.makedirs(os.path.join(root.replace(input_dir, output_dir), dir), exist_ok=True)
    for file in files:
        if file.endswith('.jpg') or file.endswith('.png'):
            img_path = os.path.join(root, file)
            print(f"Processing {img_path}")
            image = cv.resize(cv.imread(img_path), (1024, 1024), interpolation=cv.INTER_LINEAR)
            bg_rmd = remove(image)
            alpha_channel = bg_rmd[:, :, 3]
            bg_mask = (alpha_channel != 0).astype(dtype=np.uint8)

            # ! k-means
            binary_masks_kmeans = get_kmeans_masks(image, bg_mask, show_plot = False)
            mask2 = binary_masks_kmeans[1]
            image_fn = os.path.splitext(file)[0]

            destination_dir = root.replace(input_dir, output_dir)

            cv.imwrite(os.path.join(destination_dir, f"{image_fn}.jpg"), (mask2*255).astype(np.uint8))
