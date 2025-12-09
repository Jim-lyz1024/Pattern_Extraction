import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
import random

import matplotlib.pyplot as plt
import matplotlib
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.patches as mpatches
from matplotlib import cm
import seaborn as sns
from collections import Counter
import cv2 as cv


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

def plot_og_img(image_o):
    plt.imshow(cv.cvtColor(image_o, cv.COLOR_BGR2RGB)) #* Convert BGR to RGB for correct display
    plt.title('Original Image')
    plt.axis('off')
    plt.show()

def plt_processed_img(image_tensor):
    image_np = image_tensor.cpu().detach()
    image_np = image_np/image_np.max()
    image_pil = TF.to_pil_image(image_np)
    return image_pil


def plot_pattern(pattern):
    masked_images_np = pattern.permute(1, 2, 0).cpu().detach().numpy()
    # masked_images_np = np.clip(masked_images_np, 0, 1)
    plt.imshow(masked_images_np)
    plt.axis('off')
    plt.show()

def plot_binary(pattern):
    masked_images_np = pattern.squeeze(0).cpu().detach().numpy()
    plt.imshow(masked_images_np, cmap='grey')
    plt.axis('off')
    plt.show()

def plot_mask(mask, epoch, ls):
    fig, ax = plt.subplots(figsize=(12, 12))
    plt.imshow(mask, cmap='gray')
    ax.axis('off')
    plt.title(f'Epoch {epoch+1} Pattern Loss: {ls:.3f}')
    return fig

def plot_each_pattern(patterns, centers):
    #* Visualize the cropped patterns
    for i, pattern in enumerate(patterns):
        plt.imshow(cv.cvtColor(pattern, cv.COLOR_BGR2RGB))
        plt.title(f'Pattern {i} (Center: {centers[i][0]:.2f}, {centers[i][1]:.2f})')
        plt.show()

def plot_combined_patterns(patterns):
    combined_image = np.zeros_like(patterns[0])
    for i, pattern in enumerate(patterns):
        color = (np.array(matplotlib.colormaps['Set1'].colors) * 255).astype(np.uint8)[1]
        colored_pattern = np.zeros_like(pattern)
        mask = cv.cvtColor(pattern, cv.COLOR_BGR2GRAY) > 0  #* Assuming the pattern is non-zero in areas of interest
        colored_pattern[mask] = color
        #* p = cv.cvtColor(pattern, cv.COLOR_BGR2RGB)
        combined_image += colored_pattern

    plt.imshow(combined_image)
    plt.show()
    return combined_image

# def plot_mask(mask):
#     mask = mask.detach().cpu().unsqueeze(0)
#     mask_rgb = mask.repeat(3, 1, 1) 
#     mask_rgb = (1 - mask_rgb) * 255
#     plot_pattern(mask_rgb)

def plot_pattern_masks_cent(hard_pattern_masks, centroids_coor, epoch, ls, save=False):
    # Assuming hard_pattern_masks has a shape of [num_masks, height, width]
    # Assuming centroids_coor has a shape of [batch_size, num_classes, 2], but using [num_classes, 2] here
    p_bank = hard_pattern_masks.to('cpu').detach()
    num_masks, height, width = p_bank.shape
    
    # Create a figure to plot the masks
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Initialize an empty canvas to overlay the masks
    canvas = torch.zeros((3, height, width))

    # Use a colormap with 100 distinct colors
    cmap = plt.get_cmap('tab20', num_masks)

    for i in range(num_masks):
        # Get the i-th mask
        mask = p_bank[i]
        
        # Assign a unique color to the mask using the colormap
        color = torch.tensor(cmap(i)[:3]).view(3, 1, 1)  # RGB color, ignore alpha
        
        # Add the colored mask to the canvas
        canvas += mask * color

    # Clip values to be within [0, 1] range for valid RGB values
    canvas = canvas.clip(0, 1)
    
    # Plot the combined masks
    ax.imshow(canvas.permute(1, 2, 0).cpu().numpy())  # Permute to [H, W, C] for plotting
    ax.axis('off')  # Turn off the axis for better visualization

    # Plot the centroids on the mask (assuming centroids_coor has shape [num_classes, 2])
    centroids = centroids_coor.to('cpu').detach()
    
    for i in range(num_masks):
        centroid_x, centroid_y = centroids[i]  # (x, y) coordinates
        ax.scatter(centroid_x, centroid_y, color=cmap(i)[:3], s=100, edgecolor='black', zorder=2, label=f'Centroid {i+1}')

    plt.title(f'Epoch {epoch+1} Loss: {ls:.3f}')
    
    if save:
        fig.savefig(f'o_plts_w_ss_.2/epoch_{epoch+1}.png', bbox_inches='tight')
    
    return fig

def plot_pattern_masks(hard_pattern_masks, bg_mask, epoch, ls, save = False, cover_black = True):
    # Assuming pattern_bank has a shape of [100, 3, 384, 736]
    p_bank = hard_pattern_masks.to('cpu').detach()
    num_masks, height, width = p_bank.shape
    
    # Create a figure to plot the masks
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Initialize an empty canvas to overlay the masks
    canvas = torch.zeros((3, height, width))

    # Use a colormap with 100 distinct colors
    cmap = plt.get_cmap('tab20', num_masks)

    for i in range(1, num_masks):
        # Get the i-th mask
        mask = p_bank[i]
        
        # Assign a unique color to the mask using the colormap
        color = torch.tensor(cmap(i)[:3]).view(3, 1, 1)  # RGB color, ignore alpha
        
        # Add the colored mask to the canvas
        canvas += mask * color

    # Clip values to be within [0, 1] range for valid RGB values
    canvas = canvas.clip(0, 1)

    if cover_black:
        # Identify black pixels (all RGB values are zero)
        black_pixels = (canvas == 0).all(dim=0)  # Shape: [H, W]
        # print(black_pixels.shape)
        # Replace black pixels with a random color from the colormap
        if black_pixels.any():
            replacement_color = torch.tensor(cmap(1)[:3]).view(3, 1, 1)  # Get a distinct color
            canvas += black_pixels.unsqueeze(0) * replacement_color  # Reshape for assignment

    # Plot the combined masks
    # print(canvas.shape, bg_mask.shape)
    canvas = canvas.cpu() * bg_mask.cpu()
    ax.imshow(canvas.permute(1, 2, 0).cpu().numpy())  # Permute to [H, W, C] for plotting
    ax.axis('off')  # Turn off the axis for better visualization
    
    plt.title(f'Epoch {epoch+1} Loss: {ls.item():.3f}')
    if save:
        fig.savefig(f'o_plts_w_ss_.2/epoch_{epoch+1}.png', bbox_inches='tight')
    # plt.show()
    return fig

def plot_recon_mask(recon_mask, epoch, ls, save = False):
    image_np = recon_mask.permute(1, 2, 0).cpu().detach().numpy()
    image_np = image_np/image_np.max()
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(image_np)
    ax.axis('off')
    plt.title(f'Epoch {epoch+1} Pattern Loss: {ls:.3f}')
    return fig

def plot_recon_norm(class_mask_pixels_grey_normalized, epoch, ls, save = False):
    fig, ax = plt.subplots(figsize=(12, 12))
    plt.imshow((class_mask_pixels_grey_normalized).squeeze().cpu().detach().numpy(), cmap='gray')
    ax.axis('off')
    plt.title(f'Epoch {epoch+1} Pattern Loss: {ls:.3f}')
    return fig

def plot_entropy(entropy, epoch, ls, save = False):
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(entropy[0].detach().to('cpu').numpy())
    plt.title(f'Epoch {epoch+1} Entropy Loss: {ls:.3f}')
    return fig

def plot_cent_mask(class_label, centroid_rgb_logits, bg_mask, epoch, ls, save = False):
    class_indices = class_label.argmax(dim=0) 
    rgb_image_first = centroid_rgb_logits[class_indices] * bg_mask.squeeze(0).unsqueeze(-1) 
    rgb_image_first_np = rgb_image_first.detach().cpu().numpy()
    # Plot the RGB image
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(rgb_image_first_np)
    ax.axis('off')
    plt.title(f'Epoch {epoch+1} PatternLoss: {ls:.3f}')
    return fig

def plot_colors_vertically(pattern_avg_colors):
    """
    Plots each color in pattern_avg_colors as a separate square in a vertical layout.

    Parameters:
        pattern_avg_colors (torch.Tensor): Tensor of shape [batch_size, num_classes, 3] representing RGB colors.
    """
    # Move tensor to CPU and detach from the computation graph
    colors = pattern_avg_colors.detach().cpu().numpy()

    batch_size, num_classes, _ = colors.shape
    
    # Plot each color in a vertical layout
    fig, axes = plt.subplots(num_classes, 1, figsize=(2, num_classes * 2))
    if num_classes == 1:
        axes = [axes]  # Ensure axes is iterable even if there's only one color

    for i in range(num_classes):
        # Get the RGB values for the current color
        color_rgb = colors[0, i]  # Assumes batch_size is 1
        axes[i].imshow([[color_rgb]], aspect='auto')
        axes[i].axis('off')
        axes[i].set_title(f'Color {i + 1}: ({color_rgb[0]:.2f}, {color_rgb[1]:.2f}, {color_rgb[2]:.2f})')
    
    plt.tight_layout()
    plt.show()

    return fig

def crop_non_zero_regions(hard_pattern_masks):
    cropped_masks = []
    
    # Iterate over each mask in the batch
    for i in range(hard_pattern_masks.shape[0]):
        mask = hard_pattern_masks[i]  # Shape: (384, 736)

        # Find non-zero elements (returns indices where the mask is non-zero)
        non_zero_indices = torch.nonzero(mask)
        
        if non_zero_indices.numel() == 0:
            # Skip if there are no non-zero elements in the mask
            print(f"Mask {i} is completely empty.")
            continue

        # Find the bounding box for the non-zero region
        y_min, x_min = torch.min(non_zero_indices, dim=0)[0]
        y_max, x_max = torch.max(non_zero_indices, dim=0)[0]

        # Crop the mask to the bounding box
        cropped_mask = mask[y_min:y_max+1, x_min:x_max+1]  # +1 to include the boundary
        cropped_masks.append(cropped_mask)

    return cropped_masks

def get_optimizer(params, optimizer_name, lr, extra_params=None, **kwargs):
    """
    Create an optimizer for the model and optionally include extra parameters.

    Args:
        model (nn.Module): The main model.
        optimizer_name (str): Name of the optimizer (e.g., "SGD", "Adam", "AdamW", "RMSprop").
        lr (float): Learning rate.
        extra_params (iterable, optional): Additional parameters from other modules (e.g., TrainableFilter).
        **kwargs: Additional optimizer-specific arguments (e.g., momentum, weight_decay, betas).

    Returns:
        torch.optim.Optimizer: The selected optimizer.
    """
    # params = list(model.parameters())  # Get model parameters

    # Select optimizer
    if optimizer_name == "SGD":
        return torch.optim.SGD(params, lr=lr, **kwargs)
    elif optimizer_name == "Adam":
        return torch.optim.Adam(params, lr=lr, **kwargs)
    elif optimizer_name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, **kwargs)
    elif optimizer_name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr, **kwargs)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def count_unique_rgb_combinations(image_tensor):
    # Step 1: Reshape the image to group RGB values for each pixel
    # From shape [3, 384, 736] to [384 * 736, 3] (pixel RGBs grouped)
    image_reshaped = image_tensor.permute(1, 2, 0).reshape(-1, 3).cpu().numpy()

    # Step 2: Convert the RGB values to tuples for easy counting (or leave as rows)
    rgb_tuples = [tuple(pixel) for pixel in image_reshaped]

    # Step 3: Use Counter to count unique RGB combinations
    rgb_counter = Counter(rgb_tuples)

    return rgb_counter

def plot_histograms(original_image, class_masks, bins=256):
    """
    Plot the histograms of the RGB distributions for the original image and class_masks.

    Parameters:
    - original_image: Tensor of shape [batch_size, 3, height, width]
    - class_masks: Tensor of shape [batch_size, 3, height, width]
    - bins: Number of bins for the histogram (default: 256)
    """
    batch_size, channels, height, width = original_image.shape

    # Flatten the images to [batch_size, channels, num_pixels]
    original_flat = original_image.view(batch_size, channels, -1)
    class_masks_flat = class_masks.view(batch_size, channels, -1)

    # Define bin edges (normalized to [0, 1])
    bin_edges = torch.linspace(0, 1, steps=bins + 1, device=original_image.device)

    def soft_histogram(image_flat):
        """
        Compute differentiable soft histogram for image_flat.
        """
        image_flat = image_flat.unsqueeze(-1)  # [batch_size, channels, num_pixels, 1]
        bin_edges_mid = (bin_edges[:-1] + bin_edges[1:]) / 2  # Midpoints of bins
        bin_edges_mid = bin_edges_mid.view(1, 1, 1, -1)  # Shape: [1, 1, 1, bins]

        # Compute soft binning using a Gaussian kernel
        weights = torch.exp(-((image_flat - bin_edges_mid) ** 2) / (2 * (1 / bins) ** 2))
        weights = weights / weights.sum(dim=-1, keepdim=True)  # Normalize
        return weights.sum(dim=2)  # Shape: [batch_size, channels, bins]

    # Compute histograms for both images
    original_hist = soft_histogram(original_flat)
    class_masks_hist = soft_histogram(class_masks_flat)

    # Normalize histograms
    original_hist = original_hist / original_hist.sum(dim=-1, keepdim=True)
    class_masks_hist = class_masks_hist / class_masks_hist.sum(dim=-1, keepdim=True)

    # Plot histograms for each channel (R, G, B)
    colors = ['red', 'green', 'blue']
    for channel in range(channels):
        plt.figure(figsize=(10, 6))
        plt.plot(bin_edges[:-1].cpu().numpy(), 
                 original_hist[0, channel].cpu().numpy(), 
                 label='Original Image', color=colors[channel])
        plt.plot(bin_edges[:-1].cpu().numpy(), 
                 class_masks_hist[0, channel].cpu().detach().numpy(), 
                 label='Class Masks', linestyle='dashed', color=colors[channel])
        plt.title(f"Histogram Comparison - {colors[channel].capitalize()} Channel")
        plt.xlabel("Intensity Value")
        plt.ylabel("Normalized Frequency")
        plt.legend()
        plt.show()


def get_reconstruction_img(reflectance, shading):
    """
    Log input image, predicted reflectance, shading, and reconstruction to wandb.
    Args:
        input_image: Original input image tensor [B, C, H, W].
        reflectance: Predicted reflectance tensor [B, C, H, W].
        shading: Predicted shading tensor [B, 1, H, W].
        step: Current training step or epoch.
    """
    # Take the first image in the batch for logging
    reflectance_img = reflectance[0].cpu().detach()
    shading_img = shading[0].cpu().detach()

    # Normalize shading for visualization (scale to [0, 1])
    # shading_img = shading_img / shading_img.max()

    # reflectance_img = torch.clamp(reflectance_img, min = 0)
    # shading_img = torch.clamp(shading_img, min = 0)
    # Reconstructed image: Reflectance * Shading
    reconstructed_img = reflectance_img + shading_img

    # Convert tensors to PIL images (HWC format)
    reflectance_pil = TF.to_pil_image(reflectance_img)
    shading_pil = TF.to_pil_image(shading_img.repeat(3, 1, 1))  # Repeat grayscale shading to 3 channels
    reconstructed_pil = TF.to_pil_image(reconstructed_img)

    return reflectance_pil, shading_pil, reconstructed_pil
