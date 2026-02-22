import cv2
import numpy as np
from pathlib import Path
import os
from skimage import feature
import pywt


class FeatureExtractor:
    def __init__(self, config):
        self.config = config or {}

        # Determine data directories from config if available
        data_cfg = self.config.get("data", {}) if isinstance(self.config, dict) else {}
        base_dir = data_cfg.get("data_dir", "./data")
        self.real_subdir = data_cfg.get("real_dir", "real")
        self.fake_subdir = data_cfg.get("fake_dir", "fake")
        self.data_dir = Path(base_dir)

        # Whether to denoise images before feature extraction
        features_cfg = self.config.get("features", {}) if isinstance(self.config, dict) else {}
        self.denoise = bool(features_cfg.get("denoise", False))
        
    def extract_features(self):
        """Extract enhanced features from images."""
        features_list = []
        labels_list = []

        real_dir = self.data_dir / self.real_subdir
        fake_dir = self.data_dir / self.fake_subdir
        valid_ext = {'.jpg', '.jpeg', '.png'}

        real_files = []
        fake_files = []

        if real_dir.exists():
            real_files = [p for p in real_dir.glob('*.*') if p.suffix.lower() in valid_ext]
        if fake_dir.exists():
            fake_files = [p for p in fake_dir.glob('*.*') if p.suffix.lower() in valid_ext]

        total_files = len(real_files) + len(fake_files)
        progress_step = 25
        processed_count = 0

        print(
            f"Starting feature extraction (denoise={self.denoise}) | "
            f"real={len(real_files)} fake={len(fake_files)} total={total_files}",
            flush=True,
        )
        
        # Process real images
        if real_dir.exists():
            for img_file in real_files:
                try:
                    img = cv2.imread(str(img_file))
                    if img is not None:
                        img_features = self._extract_image_features(img)
                        features_list.append(img_features)
                        labels_list.append(0)  # Real label
                except Exception as e:
                    print(f"Error processing {img_file}: {e}", flush=True)
                    continue

                processed_count += 1
                if processed_count % progress_step == 0 or processed_count == total_files:
                    print(
                        f"Feature extraction progress: {processed_count}/{total_files}",
                        flush=True,
                    )
        
        # Process fake images
        if fake_dir.exists():
            for img_file in fake_files:
                try:
                    img = cv2.imread(str(img_file))
                    if img is not None:
                        img_features = self._extract_image_features(img)
                        features_list.append(img_features)
                        labels_list.append(1)  # Fake label
                except Exception as e:
                    print(f"Error processing {img_file}: {e}", flush=True)
                    continue

                processed_count += 1
                if processed_count % progress_step == 0 or processed_count == total_files:
                    print(
                        f"Feature extraction progress: {processed_count}/{total_files}",
                        flush=True,
                    )
        
        if len(features_list) == 0:
            # Create dummy data for testing
            print("No images found. Creating dummy data...", flush=True)
            features_list = np.random.randn(140, 10).astype(np.float32)
            labels_list = np.random.randint(0, 2, 140).astype(np.int64)
        else:
            features_list = np.array(features_list, dtype=np.float32)
            labels_list = np.array(labels_list, dtype=np.int64)
        
        print(
            f"Extracted {len(features_list)} samples with {features_list.shape[1]} features each",
            flush=True,
        )
        return features_list, labels_list
    
    def _extract_image_features(self, img):
        """Extract multiple features from a single image including GAN-specific artifacts."""
        features = []

        # Optionally denoise image to create "without noise" data
        processed = img.copy()
        if self.denoise:
            try:
                if len(processed.shape) == 3:
                    # Color image denoising
                    processed = cv2.fastNlMeansDenoisingColored(processed, None, 10, 10, 7, 21)
                else:
                    # Grayscale denoising
                    processed = cv2.fastNlMeansDenoising(processed, None, 10, 7, 21)
            except Exception as e:
                print(f"Warning: Denoising failed, using original image. Error: {e}", flush=True)
                processed = img

        # Convert to grayscale
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # 1. Basic statistics
        features.extend([gray.mean(), gray.std(), gray.min(), gray.max()])
        
        # 2. Histogram features - expanded
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-7)  # Normalize
        # Histogram entropy (GANs often have different distributions)
        hist_entropy = -np.sum(hist * np.log(hist + 1e-7))
        features.extend([hist_entropy, hist.std(), np.max(hist)])
        
        # 3. Frequency domain features (GANs have frequency artifacts)
        try:
            # DCT coefficients
            dct = cv2.dct(np.float32(gray) / 255.0)
            # High-frequency energy (GANs often have artifacts here)
            h, w = dct.shape
            high_freq = dct[h//2:, w//2:]
            features.extend([
                np.abs(high_freq).mean(),
                np.abs(high_freq).std(),
                np.abs(dct[:h//4, :w//4]).mean(),  # Low freq
            ])
        except:
            features.extend([0, 0, 0])
        
        # 4. Advanced texture features (GLCM-like)
        try:
            # Multiple directions for texture
            diff_h = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
            diff_v = np.abs(gray[1:, :] - gray[:-1, :]).mean()
            diff_d1 = np.abs(gray[1:, 1:] - gray[:-1, :-1]).mean()  # Diagonal
            diff_d2 = np.abs(gray[1:, :-1] - gray[:-1, 1:]).mean()  # Anti-diagonal
            features.extend([diff_h, diff_v, diff_d1, diff_d2])
        except:
            features.extend([0, 0, 0, 0])
        
        # 5. Edge features (multiple scales)
        edges_100 = cv2.Canny(gray, 100, 200)
        edges_50 = cv2.Canny(gray, 50, 150)
        features.extend([edges_100.mean(), edges_50.mean()])
        
        # 6. Noise characteristics (GANs have different noise patterns)
        try:
            # Local variance as noise measure
            kernel = np.ones((3, 3)) / 9
            local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
            local_var = cv2.filter2D((gray.astype(np.float32) - local_mean)**2, -1, kernel)
            features.extend([local_var.mean(), local_var.std()])
        except:
            features.extend([0, 0])
        
        # 7. Color coherence (GANs sometimes have color artifacts)
        if len(processed.shape) == 3:
            for channel in range(3):
                channel_img = processed[:, :, channel]
                features.extend([channel_img.mean(), channel_img.std()])
            
            # Color gradient magnitude
            try:
                grad_r = np.abs(np.gradient(processed[:, :, 0].astype(float)))
                grad_g = np.abs(np.gradient(processed[:, :, 1].astype(float)))
                grad_b = np.abs(np.gradient(processed[:, :, 2].astype(float)))
                color_grad = np.mean(grad_r) + np.mean(grad_g) + np.mean(grad_b)
                features.append(color_grad)
            except:
                features.append(0)
        
        return np.array(features)
    
    def extract_all_features(self):
        """Extract and split features."""
        features, labels = self.extract_features()
        
        # Shuffle before splitting
        indices = np.random.permutation(len(labels))
        features = features[indices]
        labels = labels[indices]
        
        # Simple split
        n_samples = len(labels)
        n_train = int(0.7 * n_samples)
        n_val = int(0.15 * n_samples)
        
        train_features = features[:n_train]
        train_labels = labels[:n_train]
        val_features = features[n_train:n_train+n_val]
        val_labels = labels[n_train:n_train+n_val]
        test_features = features[n_train+n_val:]
        test_labels = labels[n_train+n_val:]
        
        return train_features, train_labels, val_features, val_labels, test_features, test_labels
