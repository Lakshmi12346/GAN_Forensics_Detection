import numpy as np
import cv2
from scipy import stats
import pywt
import librosa
from skimage.feature import local_binary_pattern, hog
from skimage.feature import graycomatrix, graycoprops
from typing import Dict, Tuple, List
import torch

class MultiDomainFeatureExtractor:
    """
    Extracts spatial, frequency, and statistical features from images
    for GAN-generated content detection
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_vectors = {}
        
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all multi-domain features from an image
        """
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray_image = image
            
        # Extract features from each domain
        features['spatial'] = self._extract_spatial_features(gray_image)
        features['frequency'] = self._extract_frequency_features(gray_image)
        features['statistical'] = self._extract_statistical_features(gray_image)
        
        # Combine all features
        combined_features = np.concatenate([
            features['spatial'],
            features['frequency'],
            features['statistical']
        ])
        
        return {
            'combined': combined_features,
            'domain_specific': features
        }
    
    def _extract_spatial_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract spatial domain features
        """
        features = []
        
        # 1. Local Binary Patterns (LBP)
        radius = self.config['features']['spatial']['lbp_radius']
        n_points = self.config['features']['spatial']['lbp_points']
        lbp = local_binary_pattern(image, n_points, radius, method='uniform')
        hist_lbp, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3))
        hist_lbp = hist_lbp.astype("float")
        hist_lbp /= (hist_lbp.sum() + 1e-6)
        features.extend(hist_lbp)
        
        # 2. Histogram of Oriented Gradients (HOG)
        cell_size = self.config['features']['spatial']['hog_cell_size']
        block_size = self.config['features']['spatial']['hog_block_size']
        hog_features = hog(image, orientations=9, pixels_per_cell=(cell_size, cell_size),
                          cells_per_block=(block_size, block_size), block_norm='L2-Hys',
                          visualize=False, transform_sqrt=True)
        features.extend(hog_features)
        
        # 3. Gray-Level Co-occurrence Matrix (GLCM)
        glcm_distances = self.config['features']['spatial']['glcm_distances']
        glcm_angles = self.config['features']['spatial']['glcm_angles']
        
        # Quantize image to 8 levels for GLCM
        quantized = (image / 32).astype(np.uint8)
        
        for distance in glcm_distances:
            for angle in glcm_angles:
                glcm = graycomatrix(quantized, [distance], [angle], 
                                   levels=8, symmetric=True, normed=True)
                
                # Extract properties
                contrast = graycoprops(glcm, 'contrast')[0, 0]
                dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                energy = graycoprops(glcm, 'energy')[0, 0]
                correlation = graycoprops(glcm, 'correlation')[0, 0]
                
                features.extend([contrast, dissimilarity, homogeneity, energy, correlation])
        
        return np.array(features)
    
    def _extract_frequency_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract frequency domain features
        """
        features = []
        
        # 1. Fourier Transform Features
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        # Statistical features from magnitude spectrum
        features.extend([
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.max(magnitude_spectrum),
            np.min(magnitude_spectrum),
            stats.skew(magnitude_spectrum.flatten()),
            stats.kurtosis(magnitude_spectrum.flatten())
        ])
        
        # 2. Wavelet Transform Features
        wavelet = self.config['features']['frequency']['wavelet']
        level = self.config['features']['frequency']['wavelet_level']
        
        coeffs = pywt.wavedec2(image, wavelet, level=level)
        
        for i, coeff in enumerate(coeffs):
            if i == 0:
                # Approximation coefficients
                features.extend([
                    np.mean(coeff),
                    np.std(coeff),
                    np.median(coeff),
                    np.max(coeff) - np.min(coeff)
                ])
            else:
                # Detail coefficients
                for detail_coeff in coeff:
                    features.extend([
                        np.mean(detail_coeff),
                        np.std(detail_coeff),
                        np.sum(np.abs(detail_coeff))
                    ])
        
        # 3. Spectral Residual (for detecting anomalies)
        spectral_residual = self._compute_spectral_residual(image)
        features.extend([
            np.mean(spectral_residual),
            np.std(spectral_residual),
            np.max(spectral_residual)
        ])
        
        return np.array(features)
    
    def _extract_statistical_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract statistical domain features
        """
        features = []
        flat_image = image.flatten()
        
        # 1. Basic Statistical Moments
        features.extend([
            np.mean(flat_image),
            np.var(flat_image),
            stats.skew(flat_image),
            stats.kurtosis(flat_image)
        ])
        
        # 2. Histogram Features
        hist, bins = np.histogram(flat_image, 
                                 bins=self.config['features']['statistical']['histogram_bins'],
                                 density=True)
        
        # Histogram moments
        features.extend([
            np.mean(hist),
            np.std(hist),
            np.argmax(hist) / len(hist),  # Peak location (normalized)
            len(np.where(hist > np.mean(hist))[0]) / len(hist)  # Peak width
        ])
        
        # 3. Entropy
        entropy = stats.entropy(hist + 1e-10)  # Add small value to avoid log(0)
        features.append(entropy)
        
        # 4. Noise Estimation
        # Using median absolute deviation as robust noise estimator
        median = np.median(flat_image)
        mad = np.median(np.abs(flat_image - median))
        features.append(mad)
        
        # 5. Higher-order Statistics
        features.extend([
            np.percentile(flat_image, 25),  # Q1
            np.percentile(flat_image, 50),  # Median
            np.percentile(flat_image, 75),  # Q3
            np.percentile(flat_image, 90),
            np.percentile(flat_image, 95)
        ])
        
        return np.array(features)
    
    def _compute_spectral_residual(self, image: np.ndarray) -> np.ndarray:
        """
        Compute spectral residual for anomaly detection
        """
        # Convert to frequency domain
        f_transform = np.fft.fft2(image)
        magnitude = np.abs(f_transform)
        phase = np.angle(f_transform)
        
        # Compute log spectrum
        log_magnitude = np.log(magnitude + 1)
        
        # Compute spectral residual
        mean_log_magnitude = cv2.blur(log_magnitude, (3, 3))
        spectral_residual = log_magnitude - mean_log_magnitude
        
        # Inverse transform
        residual_complex = np.exp(spectral_residual + 1j * phase)
        residual_image = np.abs(np.fft.ifft2(residual_complex))
        
        return residual_image
    
    def batch_extract(self, images: List[np.ndarray]) -> Dict:
        """
        Extract features from a batch of images
        """
        batch_features = {
            'combined': [],
            'domain_specific': {
                'spatial': [],
                'frequency': [],
                'statistical': []
            }
        }
        
        for image in images:
            features = self.extract_all_features(image)
            batch_features['combined'].append(features['combined'])
            
            for domain in ['spatial', 'frequency', 'statistical']:
                batch_features['domain_specific'][domain].append(
                    features['domain_specific'][domain]
                )
        
        # Convert to numpy arrays
        for key in batch_features:
            if key == 'domain_specific':
                for domain in batch_features[key]:
                    batch_features[key][domain] = np.array(batch_features[key][domain])
            else:
                batch_features[key] = np.array(batch_features[key])
        
        return batch_features