import os
import sys
import torch
import math
import torch.nn.functional as F
from PIL import Image
from torch.optim.lr_scheduler import CyclicLR

import numpy as np
from tqdm import tqdm
from scipy import ndimage
import cv2
from rembg import remove
from matplotlib.colors import ListedColormap
import random

from utils import *
from models import *
from img_prep import *


def gumbel_softmax_sample(logits, temperature):
    """
    Draw a sample from the Gumbel-Softmax distribution.

    Parameters:
    - logits: Tensor of logits (unnormalized log probabilities)
    - temperature: Temperature parameter for controlling smoothness

    Returns:
    - A Tensor sampled from the Gumbel-Softmax distribution
    """
    #* Sample from the Gumbel distribution
    gumbel_noise = -torch.empty_like(logits).exponential_().log()
    logits = logits + gumbel_noise

    #* Apply softmax
    return F.softmax(logits / temperature, dim=1)

def gumbel_softmax(logits, temperature = 0.1, hard=True):
    """
    Gumbel-Softmax function with optional hard sampling.

    Parameters:
    - logits: Tensor of logits (unnormalized log probabilities)
    - temperature: Temperature parameter for controlling smoothness
    - hard: If True, perform hard sampling (returns one-hot vector)

    Returns:
    - A Tensor sampled from the Gumbel-Softmax distribution
    """
    y_soft = gumbel_softmax_sample(logits, temperature)

    if hard:
        #* Get the indices of the maximum value
        y_hard = torch.zeros_like(y_soft)
        y_hard.scatter_(1, y_soft.argmax(dim=1, keepdim=True), 1.0)
        #* Straight-through estimator
        return y_hard - y_soft.detach() + y_soft, y_soft
    else:
        return y_soft

def get_fur_bg_logits(input_image, rgb_logits):
    centroid_output = rgb_logits.permute(0, 3, 4, 1, 2)  # [batch, H', W', 2, 3]

    # Compute intensity of each color (sum of RGB channels)
    color_intensity = centroid_output.sum(dim=-1)  # Shape: [batch, H', W', 2]

    # Sort by intensity to ensure consistency (lower intensity → fur)
    sorted_indices = color_intensity.argsort(dim=-1)  # Shape: [batch, H', W', 2]
    sorted_centroids = torch.gather(centroid_output, dim=3, index=sorted_indices.unsqueeze(-1).expand_as(centroid_output))

    # Assign consistently:
    fur_color = sorted_centroids[:, :, :, 0, :]  # Always the darker one
    bg_color = sorted_centroids[:, :, :, 1, :]  # Always the lighter one

    #* Ensure `fur_color` and `bg_color` have shape [batch, channels, H, W] before upsampling
    fur_color = fur_color.permute(0, 3, 1, 2)  # Shape: [1, 3, 256, 256]
    bg_color = bg_color.permute(0, 3, 1, 2)  # Shape: [1, 3, 256, 256] 

    #* Upsample to match input resolution (1024x1024)
    fur_color_upsampled = F.interpolate(fur_color, size=(1024, 1024), mode='nearest')  # [1, 3, 1024, 1024]
    bg_color_upsampled = F.interpolate(bg_color, size=(1024, 1024), mode='nearest')  # [1, 3, 1024, 1024] 

    #* Compute pixel-wise distances
    pixel_dist_fur = torch.norm(input_image - fur_color_upsampled, dim=1)  # [1, 1024, 1024]
    pixel_dist_bg = torch.norm(input_image - bg_color_upsampled, dim=1)  # [1, 1024, 1024]

    fur_confidence = torch.exp(-pixel_dist_fur)
    bg_confidence = torch.exp(-pixel_dist_bg)

    # Normalize confidence (soft selection)
    total_confidence = fur_confidence + bg_confidence
    fur_weight = fur_confidence / total_confidence
    bg_weight = bg_confidence / total_confidence

    return fur_weight, bg_weight

def binary_mask_gloper(
    image_o, 
    image_fn, 
    destination_dir, 
    pxl_size = (1024, 1024), 
    kernal_filters = [4, 8, 16, 32, 128], 
    epochs = 500, 
    learning_rate = 0.001, 
    num_classes = 2, 
    optimizer_name = "AdamW", 
    rho = 0.51, 
    show_img = False
):
    preprocess = transform_prep_rgb(pxl_size)
    bg_mask = get_bg_mask(image_o, pxl_size)
    image_tensor = preprocess(image_o)
    input_image = image_tensor.unsqueeze(0).to(device)
    bg_mask = bg_mask.unsqueeze(0).to(device)

    binary_masks = []
    fur_masks = []
    # for local_size in tqdm(kernal_filters):
    for local_size in kernal_filters:
        set_seed(41)
        unet_model = UNetColorCentroidLocal(num_classes, local_size = local_size, image_size = pxl_size, kernal_sizes = kernal_filters).to(device)  
        optimizer = get_optimizer(
            list(unet_model.parameters()), 
            optimizer_name, 
            lr=learning_rate, 
        )

        for epoch in range(epochs):
            unet_model.train() 
            optimizer.zero_grad()

            pre_masked_logits, centroid_rgb_logits = unet_model(input_image)

            #* Sample from the Gumbel-Softmax distribution and get 1-hot encoding of the labels
            pre_masked_gumbel_softmax_hard, pre_masked_gumbel_softmax_soft = gumbel_softmax(pre_masked_logits, hard=True)
            gumbel_softmax_hard = pre_masked_gumbel_softmax_hard
            gumbel_mask_expanded = gumbel_softmax_hard.unsqueeze(2)  # Shape: [1, 2, 1, 512, 512]

            
            centroid_rgb_upsampled = centroid_rgb_logits.repeat_interleave(local_size, dim=3).repeat_interleave(local_size, dim=4) 
            class_mask_pixels = (gumbel_mask_expanded * centroid_rgb_upsampled).sum(dim=1)
            class_mask_pixels_masked = class_mask_pixels * bg_mask.unsqueeze(1)
            color_sim_loss = (torch.norm(input_image - class_mask_pixels, p=2, dim=1) * bg_mask.unsqueeze(1)).mean()
            

            fur_weights_1, bg_weights_1 = get_fur_bg_logits(input_image, centroid_rgb_logits)

            total_loss = color_sim_loss
            total_loss.backward()
            optimizer.step()

        eps = 1e-8    
        total_conf_1 = fur_weights_1 + bg_weights_1 + eps
        fur_1 = fur_weights_1 / total_conf_1
        bg_1  = bg_weights_1 / total_conf_1
        binary_fur_mask = (fur_1 > rho).float()
        binary_masks.append(binary_fur_mask)
        fur_masks.append(fur_1)

    for i, mask in enumerate(binary_masks):
        bg_rmd_mask = mask*bg_mask.squeeze()
        mask = bg_rmd_mask.squeeze().cpu().detach().numpy()
        out_filename = f"{image_fn}_base_{kernal_filters[i]}.png"
        mask_255 = (mask * 255).astype(np.uint8)

        out_path = os.path.join(destination_dir, out_filename)
        cv.imwrite(out_path, mask_255)

        if show_img:
            plt.imshow(mask_255, cmap = 'gray')
            # plt.imshow(mask_255, cmap = 'gray_r')
            plt.axis('off')
            plt.show()


    #* Fur mask is normalized logits
    #* binary mask is binary mask

    return gumbel_softmax_hard, binary_masks, fur_masks, bg_mask, class_mask_pixels_masked, centroid_rgb_logits



set_seed(41)
device = torch.device(f"cuda:{2}" if torch.cuda.is_available() else "cpu")

# image_o = Image.open('cat_0.jpg')
# image_path = "F:/bche264/pattern_extraction_labeled/Tiger/Original/3_-1_5_000316.jpg"
# image_o = Image.open(image_path)

# src_dir = "/raid/yil708/Datasets/ReID/Stoat"
src_dir = "/raid/yil708/Datasets/ReID/Other/Try"
dst_dir = "/raid/yil708/Code-Generation/outputs"
if not os.path.exists(src_dir):
    raise FileNotFoundError(f"Source directory '{src_dir}' does not exist.")
os.makedirs(dst_dir, exist_ok = True)
src_files = sorted(os.listdir(src_dir))

pxl_size = (1024, 1024)
# kernal_filters = [4, 8, 16, 32, 64, 128]
kernal_filters = [8]
# kernal_filters = [8]
epochs = 800
learning_rate = 0.001
num_classes = 2
optimizer_name = "AdamW"
markers = None
rho = 0.51



from time import time
# src_files = ["10_TROPHY-CAM_4_09130859_cat.jpg", "cat_1.jpg"]
for file in src_files:
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        print(f"Processing file: {file}")
        filename, ext = os.path.splitext(file)
        image_path = os.path.join(src_dir, file)
        image_o = Image.open(image_path)
        start = time()
        gumbel_softmax_hard, binary_masks, fur_masks, bg_mask, recon_image, centroid_rgb_logits = binary_mask_gloper(image_o, 
                                                                                                                     image_fn = filename, 
                                                                                                                     destination_dir = dst_dir, 
                                                                                                                     kernal_filters = kernal_filters, 
                                                                                                                     rho = rho, 
                                                                                                                     epochs = epochs)
        end = time()
        print(f"Time taken: {end - start} seconds\n")




# base_dir = r"F:/bche264/pattern_extraction_labeled"
# gumbel_softmax_hard, binary_masks, fur_masks, bg_mask, recon_image, centroid_rgb_logits = binary_mask_gloper(image_o, kernal_filters = kernal_filters, rho = rho,epochs = epochs)


# #* Getting binary mask from fur mask logits
# for i, fur_mask in enumerate(fur_masks):
#     binary_fur_mask = (fur_mask > rho).float()*bg_mask.squeeze()
#     mask = binary_fur_mask.squeeze().cpu().detach().numpy()
#     mask_255 = (mask * 255).astype(np.uint8)
#     plt.imshow(mask_255, cmap='gray')
#     plt.axis('off')
#     plt.show()

# end = time()
# print(f"Time taken: {end - start} seconds")