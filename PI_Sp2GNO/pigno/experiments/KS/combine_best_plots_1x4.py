"""
Script to combine subplots from the "best" 8-panel figure and Lyapunov error figure
into a 1x4 layout for the paper.

Extracts:
- Panel (a): Spatial Mean vs Time (from 8-panel, row 0, col 0)
- Panel (b): PDF of u (from 8-panel, row 0, col 2)
- Panel (c): Temporal Autocorrelation (from 8-panel, row 1, col 2)
- Panel (d): Ensemble Error vs Lyapunov Time (from separate error plot)
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import numpy as np
import os

# Paths to the "best" figures
BEST_DIR = "/home/subhankar/PI-Sp2GNO_review_1/PI_Sp2GNO/pigno/experiments/KS/logs/training_logs_2025-12-30_23-58-43/GraphFNO_KS1D_time_varrying_Results/model_irregular/test_results_2026-01-04_17-11-29_best"

EIGHT_PANEL_PNG = os.path.join(BEST_DIR, "ks_8panel_statistics_epoch350_N100.png")
LYAPUNOV_PNG = os.path.join(BEST_DIR, "ks_ensemble_error_vs_lyapunov_epoch350_N100.png")

OUTPUT_DIR = BEST_DIR  # Save in the same folder

def extract_subplot_from_8panel(img, row, col, nrows=2, ncols=4, 
                                 top_margin=0.07, bottom_margin=0.08,
                                 left_margin=0.04, right_margin=0.02,
                                 hspace=0.12, wspace=0.08):
    """
    Extract a subplot from the 8-panel figure.
    
    Args:
        img: The full image array
        row: Row index (0 or 1)
        col: Column index (0-3)
        nrows: Number of rows in the grid
        ncols: Number of columns in the grid
        top_margin: Fraction of image height for top margin (title area)
        bottom_margin: Fraction of image height for bottom margin
        left_margin: Fraction of image width for left margin
        right_margin: Fraction of image width for right margin
        hspace: Vertical spacing between subplots (fraction)
        wspace: Horizontal spacing between subplots (fraction)
    """
    h, w = img.shape[:2]
    
    # Calculate subplot dimensions
    plot_area_h = h * (1 - top_margin - bottom_margin)
    plot_area_w = w * (1 - left_margin - right_margin)
    
    subplot_h = (plot_area_h - (nrows - 1) * hspace * h) / nrows
    subplot_w = (plot_area_w - (ncols - 1) * wspace * w) / ncols
    
    # Calculate subplot position
    y_start = int(top_margin * h + row * (subplot_h + hspace * h))
    y_end = int(y_start + subplot_h)
    
    x_start = int(left_margin * w + col * (subplot_w + wspace * w))
    x_end = int(x_start + subplot_w)
    
    # Add some padding to include axis labels
    pad_y = int(0.015 * h)
    pad_x = int(0.015 * w)
    
    y_start = max(0, y_start - pad_y)
    y_end = min(h, y_end + pad_y)
    x_start = max(0, x_start - pad_x)
    x_end = min(w, x_end + pad_x)
    
    return img[y_start:y_end, x_start:x_end]


def main():
    print("Loading images...")
    
    # Load the images
    img_8panel = mpimg.imread(EIGHT_PANEL_PNG)
    img_lyapunov = mpimg.imread(LYAPUNOV_PNG)
    
    print(f"8-panel image shape: {img_8panel.shape}")
    print(f"Lyapunov image shape: {img_lyapunov.shape}")
    
    # The 8-panel figure is 2 rows x 4 cols
    # Panel A: row=0, col=0 (Spatial Mean vs Time)
    # Panel C: row=0, col=2 (PDF of u)
    # Panel G: row=1, col=2 (Temporal Autocorrelation)
    
    # Extract subplots from 8-panel figure
    # Fine-tuned margins based on the actual figure layout
    panel_a = extract_subplot_from_8panel(img_8panel, row=0, col=0,
                                          top_margin=0.08, bottom_margin=0.06,
                                          left_margin=0.035, right_margin=0.015,
                                          hspace=0.14, wspace=0.065)
    
    panel_c = extract_subplot_from_8panel(img_8panel, row=0, col=2,
                                          top_margin=0.08, bottom_margin=0.06,
                                          left_margin=0.035, right_margin=0.015,
                                          hspace=0.14, wspace=0.065)
    
    panel_g = extract_subplot_from_8panel(img_8panel, row=1, col=2,
                                          top_margin=0.08, bottom_margin=0.06,
                                          left_margin=0.035, right_margin=0.015,
                                          hspace=0.14, wspace=0.065)
    
    # Crop the Lyapunov error plot (remove white borders)
    # Find non-white regions
    if img_lyapunov.ndim == 3:
        gray = np.mean(img_lyapunov[:, :, :3], axis=2)
    else:
        gray = img_lyapunov
    
    # Find rows and cols that are not entirely white
    threshold = 0.98
    row_mask = np.any(gray < threshold, axis=1)
    col_mask = np.any(gray < threshold, axis=0)
    
    row_indices = np.where(row_mask)[0]
    col_indices = np.where(col_mask)[0]
    
    if len(row_indices) > 0 and len(col_indices) > 0:
        y_start, y_end = row_indices[0], row_indices[-1] + 1
        x_start, x_end = col_indices[0], col_indices[-1] + 1
        # Add small padding
        pad = 10
        y_start = max(0, y_start - pad)
        y_end = min(img_lyapunov.shape[0], y_end + pad)
        x_start = max(0, x_start - pad)
        x_end = min(img_lyapunov.shape[1], x_end + pad)
        panel_d = img_lyapunov[y_start:y_end, x_start:x_end]
    else:
        panel_d = img_lyapunov
    
    print(f"Panel A shape: {panel_a.shape}")
    print(f"Panel C shape: {panel_c.shape}")
    print(f"Panel G shape: {panel_g.shape}")
    print(f"Panel D (Lyapunov) shape: {panel_d.shape}")
    
    # Create the 1x4 figure
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), dpi=200)
    
    # Remove all axis decorations since we're displaying images
    for ax in axes:
        ax.axis('off')
    
    # Display the panels
    axes[0].imshow(panel_a)
    axes[0].set_title('(a) Spatial Mean vs Time', fontsize=12, fontweight='bold', pad=5)
    
    axes[1].imshow(panel_c)
    axes[1].set_title('(b) PDF of $u$', fontsize=12, fontweight='bold', pad=5)
    
    axes[2].imshow(panel_g)
    axes[2].set_title('(c) Temporal Autocorrelation', fontsize=12, fontweight='bold', pad=5)
    
    axes[3].imshow(panel_d)
    axes[3].set_title('(d) Ensemble Error vs $t/\\tau_L$', fontsize=12, fontweight='bold', pad=5)
    
    plt.tight_layout()
    
    # Save the combined figure
    output_png = os.path.join(OUTPUT_DIR, "ks_1x4_combined_best.png")
    output_pdf = os.path.join(OUTPUT_DIR, "ks_1x4_combined_best.pdf")
    
    plt.savefig(output_png, bbox_inches='tight', dpi=300, facecolor='white')
    plt.savefig(output_pdf, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nSaved combined 1x4 figure to:")
    print(f"  PNG: {output_png}")
    print(f"  PDF: {output_pdf}")


if __name__ == "__main__":
    main()
