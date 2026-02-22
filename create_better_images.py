import numpy as np
import cv2
import os
from scipy import ndimage

# Create directories
os.makedirs("data/real", exist_ok=True)
os.makedirs("data/fake", exist_ok=True)

print("Creating realistic test images...")

# Function to create "real" images (more natural)
def create_real_image():
    # Base noise
    img = np.random.randn(128, 128, 3) * 25 + 128
    
    # Add some structure (gradients)
    x = np.linspace(0, 1, 128)
    y = np.linspace(0, 1, 128)
    xx, yy = np.meshgrid(x, y)
    
    # Add gradient
    gradient = xx * 50 - 25
    img[:, :, 0] += gradient  # Red channel
    img[:, :, 1] += gradient[::-1, :] * 0.7  # Green channel
    img[:, :, 2] += gradient[:, ::-1] * 0.5  # Blue channel
    
    # Add some blur (more natural)
    img = ndimage.gaussian_filter(img, sigma=0.5)
    
    # Add subtle noise
    img += np.random.randn(128, 128, 3) * 5
    
    # Clip and convert
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img

# Function to create "fake" images (GAN-like artifacts)
def create_fake_image():
    # Start with smoother base
    img = np.random.rand(128, 128, 3) * 200 + 28
    
    # Add checkerboard pattern (common GAN artifact)
    checker = np.indices((128, 128)).sum(axis=0) % 2
    checker = checker * 20 - 10  # Scale to -10 to 10
    
    # Add to all channels
    for c in range(3):
        img[:, :, c] += checker * (0.5 + c * 0.1)
    
    # Add high-frequency noise (common in GANs)
    hf_noise = np.random.randn(128, 128, 3) * 15
    img += hf_noise
    
    # Sharpen (GANs often produce overly sharp images)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    img = cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 10.0), -0.5, 0)
    
    # Clip and convert
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img

# Create 100 real and 100 fake images
print("Creating 100 real images...")
for i in range(100):
    img = create_real_image()
    cv2.imwrite(f"data/real/real_{i:03d}.jpg", img)

print("Creating 100 fake images...")
for i in range(100):
    img = create_fake_image()
    cv2.imwrite(f"data/fake/fake_{i:03d}.jpg", img)

print("✓ Created 200 test images (100 real, 100 fake)")
print("Real images: More natural gradients, smoother transitions")
print("Fake images: Checkerboard artifacts, high-frequency noise, oversharpened")
