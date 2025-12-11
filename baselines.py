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


def get_kmeans_masks(image, bg_mask, k = 2, show_plot = False):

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
    
    if show_plot:
        plt.figure(figsize=(10, 5))
        for i in range(k):
            plt.subplot(1, k, i + 1)
            plt.imshow(binary_masks[i], cmap='gray')
            plt.title(f'Cluster {i}')
            plt.axis('off')
        plt.show()

    return binary_masks



device = "cuda" if torch.cuda.is_available() else "cpu"

# image_path = 'cow_2.jpg'
image_path = 'giraf.jpg'
image = cv.resize(cv.imread(image_path), (1024, 1024), interpolation=cv.INTER_LINEAR)
bg_rmd = remove(image)
alpha_channel = bg_rmd[:, :, 3]
bg_mask = (alpha_channel != 0).astype(dtype=np.uint8)


# ! k-means
binary_masks_kmeans = get_kmeans_masks(image, bg_mask, show_plot = True)
