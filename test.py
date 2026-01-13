import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def apply_neighbor_filter(image, threshold=75):
    """Set a bit to 0 if threshold or more of its 9x9 adjacent bits are 0 (black)"""
    filtered = image.copy()
    height, width = image.shape
    
    # Pad the image to handle borders (4 pixels on each side for 9x9)
    padded = np.pad(image, pad_width=4, mode='edge')
    
    # Iterate through each pixel
    for i in range(height):
        for j in range(width):
            # Extract 9x9 neighborhood (excluding center)
            neighborhood = padded[i:i+9, j:j+9]
            
            # Count black pixels (0s) in the 80 neighbors
            # Exclude the center pixel by creating a mask
            mask = np.ones((9, 9), dtype=bool)
            mask[4, 4] = False
            neighbors = neighborhood[mask]
            
            black_count = np.sum(neighbors == 0)
            
            # If threshold or more neighbors are black, set center to 0
            if black_count > threshold:
                filtered[i, j] = 0
    
    return filtered

def main():
    # Load with memory mapping to avoid loading everything into RAM 
    image_path = Path(__file__).parent / 'train' / 'attic' / '000015.npy'
    photoncube = np.load(image_path, mmap_mode="r")
    print(f"Photon cube shape: {photoncube.shape}")

    # Take first three frames and unpack bits along the depth axis
    bitplanes = np.unpackbits(photoncube[:3], axis=2)
    print(f"Bitplanes shape: {bitplanes.shape}")

    # Sum the first three images
    summed_image = (bitplanes[0, :, :, 0].astype(float) + 
                    bitplanes[1, :, :, 0].astype(float) + 
                    bitplanes[2, :, :, 0].astype(float))
    print(f"Summed image shape: {summed_image.shape}")
    
    # Apply neighbor filter from main.py
    filtered_image = apply_neighbor_filter(summed_image)
    
    # Display original sum and filtered result
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Summed image
    im1 = axes[0].imshow(summed_image, cmap='gray')
    axes[0].set_title('Sum of First Three Frames')
    plt.colorbar(im1, ax=axes[0], label='Summed Value')
    
    # Filtered image
    im2 = axes[1].imshow(filtered_image, cmap='gray')
    axes[1].set_title('Neighbor Filtered (9x9)')
    plt.colorbar(im2, ax=axes[1], label='Filtered Value')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
