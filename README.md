# Real vs AI-Generated Image Detector

A deep-learning project that classifies an input image as **REAL** (camera-captured) or **AI-GENERATED**. The project uses **EfficientNet-B0** with PyTorch and includes training, evaluation, and single-image prediction scripts.

> **Important:** This is an experimental classifier, not a forensic authenticity verifier. Its prediction and softmax scores are not proof that an image is real or AI-generated. Performance on images from sources or camera devices not represented in the training data may differ substantially.

## Project status

- Model: EfficientNet-B0
- Input size: 224 × 224
- Classes: `real` and `fake` (AI-generated)
- Best checkpoint: `outputs/models/best_efficientnet_b0.pth`
- Best checkpoint selected using validation loss: epoch 3
- Training run: 5 epochs
- Evaluation: held-out test split

## Results

The following results are from the project's recorded evaluation on its held-out test set:

| Metric | Result |
|---|---:|
| Test images evaluated | 11,992 |
| Test accuracy | 94.81% |
| ROC-AUC | 0.9888 |
| Real images | 5,997 |
| AI-generated images | 5,995 |

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| REAL | 0.94 | 0.95 | 0.95 | 5,997 |
| AI-GENERATED | 0.95 | 0.94 | 0.95 | 5,995 |

### Confusion matrix

| Actual \ Predicted | REAL | AI-GENERATED |
|---|---:|---:|
| REAL | 5,709 | 288 |
| AI-GENERATED | 334 | 5,661 |

The test set contained 11,992 images, and all 11,992 were evaluated. These figures describe this dataset and evaluation setup only; they should not be interpreted as guaranteed real-world accuracy.

## Repository structure

```text
Real-AI-Image-Detector/
├── outputs/
│   ├── evaluation/
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.png
│   │   └── test_metrics.json
│   └── models/
│       └── best_efficientnet_b0.pth
├── src/
│   ├── check_dataset.py
│   ├── check_missing_sequence.py
│   ├── check_quarantine_missing.py
│   ├── class_analysis.py
│   ├── create_split_manifest.py
│   ├── dataset_analysis.py
│   ├── evaluate_model.py
│   ├── find_duplicates.py
│   ├── predict.py
│   ├── quarantine_bad_image.py
│   ├── quarantine_corrupt.py
│   ├── quarantine_duplicates.py
│   ├── rgb_preprocess_check.py
│   └── train_model.py
├── .gitignore
└── Real vs AI-Generated Image Detector.pdf
```

The dataset, quarantined images, local test images, generated split manifest, and training-resume checkpoint are intentionally not included in this repository.

## Model and preprocessing

- Backbone: torchvision EfficientNet-B0.
- Classifier head: dropout (`p=0.30`) followed by a linear layer with two output classes.
- Class mapping: `real = 0`, `fake = 1`.
- Input: RGB image, resized and center-cropped to 224 × 224.
- Normalization: ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- Prediction preprocessing also handles transparent images by compositing them onto a white background and downsizes very large images before inference.

## Requirements

The training environment used for the recorded run included:

- Python 3.13
- PyTorch with CUDA support
- torchvision
- scikit-learn
- Pillow

A CUDA-capable NVIDIA GPU is recommended for training. CPU inference may also be possible, but will generally be slower.

Install the dependencies in a virtual environment. For example, in Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install compatible builds of PyTorch and torchvision for your machine from the official PyTorch installation selector:
https://pytorch.org/get-started/locally/

Then install the other packages used by the scripts:

```powershell
python -m pip install scikit-learn Pillow numpy
```

Check whether PyTorch can access CUDA:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

The exact dependency versions can vary by operating system, Python version, and CUDA runtime. Use mutually compatible PyTorch and torchvision builds.

## Dataset setup

The dataset is not stored in this Git repository. Place your dataset locally using the folder structure expected by the scripts:

```text
dataset/
├── train/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

- `real/`: camera-captured images.
- `fake/`: AI-generated images.

The scripts use dataset paths relative to the project layout. Keep the folder names consistent. Review the dataset-checking and split-manifest scripts before starting a new training run.

## Usage

Run commands from the repository root.

### 1. Check the dataset

```powershell
python .\src\check_dataset.py
```

Other dataset inspection and quality-control scripts are available in `src/`, including class analysis, duplicate detection, missing-sequence checks, and corrupt-image quarantine utilities. Review each script before running it because quarantine utilities may move files.

### 2. Create the train/validation split manifest

```powershell
python .\src\create_split_manifest.py
```

The recorded experiment used 43,157 training images and 4,794 validation images. The held-out test split was kept separate for final evaluation.

### 3. Train the model

```powershell
python .\src\train_model.py
```

Training settings and paths are defined in the script. Check the configuration before running, especially if your dataset layout or hardware differs. Training can take significant time and GPU memory.

### 4. Evaluate the trained model

```powershell
python .\src\evaluate_model.py
```

The evaluation script uses the best saved checkpoint and writes evaluation outputs under `outputs/evaluation/`.

### 5. Predict one image

```powershell
python .\src\predict.py "C:\path\to\your\image.jpg"
```

Replace the example path with the actual path to an image on your computer. The script reports the predicted class and model scores.

## Understanding prediction scores

The model uses softmax to produce scores for its two classes. These are model scores, **not calibrated probabilities of authenticity**. A high score does not establish that an image is genuine or AI-generated. Images from unseen cameras, editing workflows, social-media compression, or different generative models can produce false predictions.

For responsible evaluation, test the model on a separate, representative collection of images from sources that were not used during training or validation. Inspect false positives and false negatives rather than relying on accuracy alone.

## Current limitations

- The model has been evaluated on one held-out dataset; performance on unrelated real-world images may be lower.
- Dataset/source bias and domain shift can affect predictions.
- Softmax scores are not calibrated authenticity confidence.
- EXIF/metadata analysis, camera identification, Grad-CAM visualization, and the FastAPI/React interface are planned extensions, not capabilities established by the scripts currently included here.
- Large images should be handled with sensible upload and image-dimension limits in any future web application.

## Future improvements

- Evaluate on independent camera-captured images and newer AI-generated image sources.
- Audit dataset provenance and reduce source-specific shortcuts.
- Calibrate scores and select operating thresholds using a separate validation process.
- Add explainability with Grad-CAM.
- Add metadata and EXIF inspection as supporting signals, not definitive proof.
- Build a FastAPI backend and a React upload interface.

## License and dataset

No license or dataset redistribution permission is declared in this repository at present. Check the licenses and usage terms of the original dataset, pretrained weights, and dependencies before redistributing them or using the project commercially.

## Author

**DhananjayLogDMax**

GitHub repository: https://github.com/DhananjayLogDMax/real-vs-ai-image-detector
