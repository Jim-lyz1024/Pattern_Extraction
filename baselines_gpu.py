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

    # move data to GPU for k-means; keep np copies for later I/O
    image_tensor = torch.as_tensor(image, device=device)
    bg_mask_tensor = torch.as_tensor(bg_mask.astype(bool), device=device)

    foreground_pixels = image_tensor[bg_mask_tensor].float()  # (N, 3)

    if foreground_pixels.numel() == 0:
        return np.zeros((0, *bg_mask.shape), dtype=np.uint8)

    # simple k-means implemented in torch so it can run on GPU
    max_iter = 100
    n_samples = foreground_pixels.shape[0]
    init_idx = torch.randperm(n_samples, device=device)[:k]
    centers = foreground_pixels[init_idx].clone()

    for _ in range(max_iter):
        distances = torch.cdist(foreground_pixels, centers)  # (N, k)
        labels = distances.argmin(dim=1).to(torch.int32)

        counts = torch.bincount(labels, minlength=k).float().unsqueeze(1)
        sums = torch.zeros_like(centers)
        sums.scatter_add_(0, labels[:, None].expand(-1, 3), foreground_pixels)

        new_centers = sums / counts.clamp(min=1.0)
        empty = counts.squeeze(1) == 0
        if empty.any():
            # re-seed empty clusters to random points
            new_centers[empty] = foreground_pixels[torch.randperm(n_samples, device=device)[: empty.sum()]]

        shift = (centers - new_centers).abs().max()
        centers = new_centers
        if shift < 1e-4:
            break

    # Build label image
    label_image = torch.full(bg_mask_tensor.shape, -1, device=device, dtype=labels.dtype)
    label_image[bg_mask_tensor] = labels

    # Generate binary masks
    binary_masks = torch.stack(
        [(label_image == i).to(torch.uint8) * bg_mask_tensor.to(torch.uint8) for i in range(k)],
        dim=0,
    )

    if sort_masks:
        mask_sizes = binary_masks.view(k, -1).sum(dim=1)
        sorted_indices = torch.argsort(mask_sizes, descending=True)
        binary_masks = binary_masks[sorted_indices]

    if return_largest_only and len(binary_masks) > 0:
        binary_masks = binary_masks[:1]

    num_masks = binary_masks.shape[0]
    binary_masks_np = binary_masks.cpu().numpy()

    if show_plot:
        plt.figure(figsize=(10, 5))
        for i in range(num_masks):
            plt.subplot(1, num_masks, i + 1)
            plt.imshow(binary_masks_np[i], cmap='gray')
            plt.title(f'Cluster {i}')
            plt.axis('off')
        plt.show()

    # Save each mask and the extracted pattern for that cluster
    # for i, mask in enumerate(binary_masks_np):
    #     mask_255 = (mask * 255).astype(np.uint8)
    #     mask_path = os.path.join(output_dir, f"kmeans_mask_{i}.png")
    #     cv.imwrite(mask_path, mask_255)

    return binary_masks_np



device = "cuda" if torch.cuda.is_available() else "cpu"

# image_path = 'cow_2.jpg'
# image_path = '/data/clou785/ReID/Skink_ID_Split_V3/query/1921_-1_0_Wildlife-ow05-03-00-05R.jpg'
# image = cv.resize(cv.imread(image_path), (1024, 1024), interpolation=cv.INTER_LINEAR)
# bg_rmd = remove(image)
# alpha_channel = bg_rmd[:, :, 3]
# bg_mask = (alpha_channel != 0).astype(dtype=np.uint8)

input_dir = '/data/clou785/ReID/Skink_ID_Split_V3/query'
output_dir = '/data/clou785/ReID/Skink_kmeans_masks/query'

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
