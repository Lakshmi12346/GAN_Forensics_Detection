Cross-Domain Forgery Detection System
https://img.shields.io/badge/GAN-Forensics-blue
https://img.shields.io/badge/Python-3.8%252B-green
https://img.shields.io/badge/PyTorch-2.0%252B-orange
https://img.shields.io/badge/License-MIT-yellow

A machine learning system for detecting AI-generated (GAN/Diffusion) forgeries across multiple domains (faces, healthcare images, and financial documents) using handcrafted features and a lightweight MLP classifier.

📋 Overview
This project implements a complete pipeline for cross-domain image forgery detection. The system analyzes statistical, texture, edge, color, frequency, and noise-related features extracted from images, then feeds them into a configurable classifier. The current default model is a lightweight MLP that operates on the feature vector and distinguishes between real photographs and AI‑generated images (GAN/Diffusion) across three domains: faces, healthcare images, and financial/invoice documents.
In addition, a publication-ready deep learning branch implements the research project:

"A Cross-Domain Framework for Detecting GAN- and Diffusion-Generated Forgeries"

This branch uses an end-to-end hybrid CNN + Transformer architecture operating directly on 224×224 RGB images with multi-scale feature fusion and dual classification heads (6-way forgery labels and 3-way domain labels).

🔍 Key Features
- Cross-domain detection: Faces, healthcare images, and financial/invoice documents
- AI vs real classification: Real vs AI-generated (GAN/Diffusion) forgeries
- MLP classifier (default) with optional CNN–Transformer model
- Multi-feature extraction: 25+ handcrafted features (statistics, texture, edges, color, frequency, noise)
- Stratified k-fold evaluation: Optional 5‑fold cross-validation for robust reporting
- Web app: Local Flask interface for single‑image upload and inspection
- GAN vs Diffusion hinting: Heuristic detection from image artifacts + filename tokens
- Complete pipeline: Feature extraction, training, evaluation, metrics, and visualizations

🚀 Quick Start
Prerequisites
Python 3.8 or higher

4GB RAM minimum

2GB free disk space

Installation
Clone the repository

bash
git clone https://github.com/yourusername/GAN_Forensics_Detection.git
cd GAN_Forensics_Detection
Create virtual environment (recommended)

bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Linux/Mac
source venv/bin/activate
Install dependencies

bash
pip install -r requirements.txt
If requirements.txt doesn't exist, install manually:

bash
pip install torch torchvision opencv-python scikit-learn matplotlib seaborn tqdm pyyaml numpy pandas
📁 Project Structure (classical feature-based pipeline)
text
GAN_Forensics_Detection/
│
├── src/                              # Source code
│   ├── feature_extractor.py          # Handcrafted feature extraction
│   ├── models/
│   │   ├── gan_forensics_model.py    # MLP classifier
│   │   └── cnn_transformer_model.py  # Hybrid CNN–Transformer classifier
│   ├── train.py                      # Training loop
│   ├── evaluate.py                   # Evaluation & metrics
│   └── utils/
│       └── logger.py                 # Logging utilities
│
├── data/                             # Dataset
│   ├── real/, fake/                  # Flattened real / fake images used by the pipeline
│   └── raw/                          # Optional raw domains
│       ├── faces/{real,fake}
│       ├── medical/{real,fake}
│       └── invoices/{real,fake}
│
├── models/
│   └── saved_models/
│       └── best_model.pth            # Trained weights for inference
│
├── results/                          # Output files
│   ├── training_history.csv          # Training metrics
│   ├── evaluation_metrics.csv        # Evaluation results (single split)
│   └── cv/                           # k‑fold cross‑validation summaries
│
├── web_app.py                        # Flask web interface for single images
├── cross_validate.py                 # Stratified k‑fold evaluation script
├── config.yaml                       # Configuration file
├── main.py                           # Main CLI entry point
└── README.md                         # This file

📁 Project Structure (deep learning research branch)

models/
  cnn_backbone.py          # ResNet50 backbone
  transformer_encoder.py   # Transformer encoder stack + positional encoding
  fusion_block.py          # Attention-based multi-scale fusion
  hybrid_model.py          # Full hybrid CNN+Transformer with dual heads

utils/
  dataset_loader.py        # 6-class dataset + StratifiedKFold utilities
  preprocessing.py         # Augmentations and normalization

training/
  train.py                 # Single-split training script
  kfold_train.py           # 3-fold stratified cross-validation training

evaluation/
  metrics.py               # Accuracy / precision / recall / F1 / ROC-AUC
  plots.py                 # Confusion matrix and ROC curve plotting

explainability/
  gradcam.py               # Grad-CAM for CNN branch
  attention_visualization.py  # Transformer attention map visualization
🎯 Usage
1. Prepare Your Data
At training time the pipeline expects a binary real/fake split under `data/`:

- Real images: `data/real/` (supports .jpg, .png, .jpeg)
- Fake/AI images: `data/fake/` (GAN or diffusion generated)

You can still organize your raw data by domain (faces, healthcare, invoices) under `data/raw/` and then copy or export the final training set into `data/real` and `data/fake`.

Example minimal structure used by the code:

text
data/
├── real/
│   ├── face_real_001.jpg
│   ├── healthcare_real_002.png
│   └── invoice_real_003.png
└── fake/
  ├── face_fake_gan_001.jpg
  ├── healthcare_fake_diffusion_002.png
  └── invoice_fake_gan_003.png
2. Run the Full Pipeline (training + evaluation)
bash
python main.py --mode full_pipeline
This will:

Extract features from all images

Split data into training, validation, and test sets

Train the neural network model

Evaluate performance on test data

Generate visualizations and reports

3. Other Operation Modes
Extract features only:

bash
python main.py --mode extract_features
Train only (no evaluation):

bash
python main.py --mode train
Evaluate an already trained model:

bash
python main.py --mode evaluate
\n
🔄 Updated run guide (current code)

The current simplified pipeline in this repository supports these modes:

- Full pipeline (recommended):

  - `python main.py --mode full_pipeline`

    - Clears old results in `results/`.
    - Extracts features from images in `data/` (configurable via `config.yaml`).
    - Trains the selected model.
    - Evaluates on the test split and saves metrics/plots.

- Train only:

  - `python main.py --mode train`

- Evaluate only (using saved best model):

  - `python main.py --mode evaluate`

To point the pipeline to a cleaned dataset, use:

bash
python main.py --mode full_pipeline --data_dir ./data/processed --real_dir real --fake_dir fake

Model type is controlled in `config.yaml` under the `model` section:

yaml
model:
  type: mlp                  # "mlp" (default) or "cnn_transformer"
  hidden_dims: [128, 64, 32]
  num_classes: 2             # Real vs Fake
  dropout: 0.4

For 5-fold stratified cross-validation (for reports):

bash
python cross_validate.py --config config.yaml --n_splits 5

This writes per-fold metrics to `results/cv/` and a summary to `results/cv/cv_results.csv`.
4. Using Custom Configuration
Modify config.yaml to adjust:

yaml
model:
  input_dim: 25          # Number of features (auto-detected)
  hidden_dims: [128, 64, 32]  # Hidden layer sizes
  num_classes: 2         # Binary classification
  dropout: 0.4          # Dropout rate for regularization

training:
  batch_size: 32        # Training batch size
  epochs: 100           # Maximum training epochs
  learning_rate: 0.001  # Learning rate
  weight_decay: 0.01    # L2 regularization
  early_stopping_patience: 15  # Early stopping patience
📊 Features Extracted
The system extracts 25+ features from each image:

Basic Statistics

Mean intensity

Standard deviation

Minimum intensity

Maximum intensity

Histogram Features

Normalized histogram bins

Distribution characteristics

Histogram entropy

Texture Analysis

Horizontal gradient differences

Vertical gradient differences

Diagonal texture differences

Edge Detection

Multi-scale Canny edge density

Frequency Features

DCT low/high frequency energy

Frequency variance

Noise and Color Analysis

Local noise variance

Per-channel statistics

Color gradient magnitude

🧠 Model Architecture
The neural network consists of:

Input layer: Adapts to number of extracted features

Hidden layers: Configurable fully connected layers with BatchNorm and ReLU

Dropout: Regularization to prevent overfitting

Output layer: Binary classification (Real vs Fake)

text
Input (n_features) → FC Layer(s) → BatchNorm → ReLU → Dropout
                    → Output Layer (2 neurons)
📈 Performance Metrics
The system evaluates performance using:

Accuracy: Overall correct predictions

Confusion Matrix: True/False positives/negatives

Training History: Loss and accuracy over epochs

ROC Curve: Trade-off between true positive and false positive rates

Class Distribution: Balance of predictions

🛠️ Advanced Usage
Custom Feature Extraction
Modify src/feature_extractor.py to add new features:

python
def _extract_custom_features(self, img):
    """Add your custom feature extraction logic here."""
    features = []
    # Your custom feature calculation
    features.append(custom_feature)
    return features
Using Pre-trained Models
Load a trained model for inference:

python
import torch
from src.models.gan_forensics_model import GANForensicsModel

# Load model configuration
model = GANForensicsModel(input_dim=10, hidden_dims=[32, 16])
model.load_state_dict(torch.load('models/saved_models/best_model.pth'))
model.eval()

# Make prediction
with torch.no_grad():
    prediction = model(features_tensor)
Batch Processing
Process multiple images in batch mode:

bash
# Create a script for batch processing
python batch_process.py --input_dir ./new_images --output_file ./predictions.csv
🧪 Testing
Unit Tests
bash
# Run basic tests
python -m pytest tests/ -v
Integration Test
bash
# Test the complete pipeline with sample data
python test_pipeline.py
Performance Benchmark
bash
# Benchmark on different hardware
python benchmark.py --num_samples 1000
📝 Results Interpretation
Understanding Outputs
training_history.csv: Monitor for overfitting

Train loss decreasing, validation loss increasing → Overfitting

Both decreasing steadily → Good training

Plateau in both → Consider adjusting learning rate

confusion_matrix.png:

High diagonal values → Good classification

Off-diagonal values → Misclassifications to analyze

evaluation_metrics.csv:

Accuracy > 70% → Good performance

Accuracy 60-70% → Moderate performance

Accuracy < 60% → Needs improvement

Improving Performance
Add more training data

Collect diverse real and fake images

Ensure balanced classes

Feature engineering

Add frequency domain features

Include deep learning embeddings

Add metadata features

Model tuning

Adjust hidden layer sizes

Tune dropout rates

Experiment with different optimizers

🔧 Troubleshooting
Common Issues
"No module named 'src'"

bash
# Run from project root directory
cd /path/to/GAN_Forensics_Detection
"No images found"

Ensure images are in data/real/ and data/fake/

Check file extensions (.jpg, .png, .jpeg)

Verify image files are not corrupted

Memory errors

Reduce batch size in config.yaml

Resize images to smaller dimensions

Use fewer features

Poor accuracy

Check data quality (clear distinction real/fake)

Increase training data

Tune hyperparameters in config.yaml

Logs and Debugging
Check log files for detailed information:

bash
# View system logs
cat gan_forensics.log

# View error details
tail -f gan_forensics.log | grep -i error
Enable debug mode for more information:

bash
python main.py --mode full_pipeline --debug true
📚 Technical Details
Algorithms Used
Feature Extraction: OpenCV-based image processing

Classification: Fully connected neural network

Optimization: Adam with weight decay

Regularization: Dropout and early stopping

Computational Requirements
Minimum: 4GB RAM, 2-core CPU

Recommended: 8GB RAM, 4-core CPU, GPU for training

Storage: 1GB for code + data

Performance Characteristics
Feature extraction: ~0.1s per image

Training: ~1 minute per 100 epochs (200 images)

Inference: ~0.01s per image

🤝 Contributing
We welcome contributions! Here's how:

Fork the repository

Create a feature branch

bash
git checkout -b feature/your-feature
Commit your changes

bash
git commit -m "Add your feature"
Push to the branch

bash
git push origin feature/your-feature
Open a Pull Request

Areas for Contribution
New feature extraction methods

Improved model architectures

Additional evaluation metrics

Better visualization tools

Documentation improvements

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
Built with PyTorch, OpenCV, and scikit-learn

Inspired by research in digital image forensics

Thanks to all contributors and testers

📞 Support
For help and support:

Check the documentation: This README and code comments

Review issues: Search existing issues on GitHub

Create an issue: For bugs or feature requests

Contact: [Your email or contact method]

📊 Citation
If you use this project in your research, please cite:

bibtex
@software{gan_forensics_detection,
  title = {GAN Forensics Detection System},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/GAN_Forensics_Detection}
}
🚀 Roadmap
Planned Features
Deep learning feature extraction (CNN embeddings)

Support for video frame analysis

Web interface for easy testing

Real-time detection capability

Ensemble methods for improved accuracy

Support for specific GAN architectures (StyleGAN, DALL-E, etc.)

Current Version
Version: 1.0.0

Status: Production Ready

Last Updated: January 2024

<div align="center"> <p>Made with ❤️ for the AI safety community</p> <p>Detect the synthetic, preserve the authentic</p> </div># GAN_Forensics_Detection
