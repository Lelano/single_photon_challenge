import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from zipfile import ZipFile
import imageio.v3 as iio

def linearrgb_to_srgb(image):
    """Convert linear RGB to sRGB color space"""
    return np.where(
        image <= 0.0031308,
        12.92 * image,
        1.055 * (image ** (1/2.4)) - 0.055
    )

def spc_avg_to_rgb(image, factor=1.0):
    """Simple tone mapping for single photon camera response"""
    return image * factor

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

def naivesum(
    testset: Path,
    tonemap: bool = False,
    invert_response: bool = False,
    batch_size: int = 1024,
):
    """Sum the last batch_size binary frames and save as images"""
    with ZipFile("submission.zip", "w") as zipf:
        for binary_path in testset.glob("**/*.npy"):
            # Unpack and average last few binary frames
            pc = np.load(binary_path)
            pc = np.unpackbits(pc[-batch_size:], axis=2)
            im = pc.sum(axis=0) / batch_size

            # Optionally invert the single photon camera's response 
            # function and tonemap the image back to sRGB  
            im = spc_avg_to_rgb(im, factor=0.5) if invert_response else im
            im = linearrgb_to_srgb(im) if tonemap else im

            # Convert to uint8 and save into zipfile
            im = (np.clip(im, 0, 1) * 255).astype(np.uint8)
            
            # Create output path
            output_path = binary_path.with_suffix(".png").relative_to(testset)
            with zipf.open(str(output_path), "w") as f:
                iio.imwrite(f, im, extension=".png")
            
            print(f"Processed: {binary_path.name}")

def main():
    # Load with memory mapping to avoid loading everything into RAM 
    image_path = Path(__file__).parent / 'train' / 'attic' / '000015.npy'
    photoncube = np.load(image_path, mmap_mode="r")
    print(f"Photon cube shape: {photoncube.shape}")

    # Take first two frames and unpack bits along the depth axis
    bitplanes = np.unpackbits(photoncube[:2], axis=2)
    print(f"Bitplanes shape: {bitplanes.shape}")

    # Apply neighbor filter to both frames
    filtered_frame1 = apply_neighbor_filter(bitplanes[0, :, :, 0])
    filtered_frame2 = apply_neighbor_filter(bitplanes[1, :, :, 0])

    # Display the first and second frames in the same plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    
    # First frame - original
    im1 = axes[0, 0].imshow(bitplanes[0, :, :, 0], cmap='gray')
    axes[0, 0].set_title('First Frame - Original')
    plt.colorbar(im1, ax=axes[0, 0], label='Bit Value')
    
    # First frame - filtered
    im2 = axes[0, 1].imshow(filtered_frame1, cmap='gray')
    axes[0, 1].set_title('First Frame - Filtered')
    plt.colorbar(im2, ax=axes[0, 1], label='Bit Value')
    
    # Second frame - original
    im3 = axes[1, 0].imshow(bitplanes[1, :, :, 0], cmap='gray')
    axes[1, 0].set_title('Second Frame - Original')
    plt.colorbar(im3, ax=axes[1, 0], label='Bit Value')
    
    # Second frame - filtered
    im4 = axes[1, 1].imshow(filtered_frame2, cmap='gray')
    axes[1, 1].set_title('Second Frame - Filtered')
    plt.colorbar(im4, ax=axes[1, 1], label='Bit Value')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()