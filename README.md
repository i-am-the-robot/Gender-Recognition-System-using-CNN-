# Eye-Based Gender Classification using CNN

A deep learning model that classifies gender from eye images using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## Project Overview

This project trains a binary image classifier to predict gender (male/female) from cropped eye images. The model is trained on labelled eye image data and achieves ~95% training accuracy and ~90% validation accuracy after 25 epochs.

---

## Dataset

- **Source:** `eye_gender_data` (via Kaggle)
- **Training labels:** `Training_set.csv` — maps each image filename to a gender label (`male` / `female`)
- **Images:** JPEG eye images stored in a `train/` folder

---

## Model Architecture

| Layer | Details |
|---|---|
| Input | `(30, 30, 3)` — resized RGB images |
| Conv2D | 16 filters, 3×3, ReLU |
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 32 filters, 3×3, ReLU |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| GlobalAveragePooling2D | — |
| Dense | 32 units, ReLU |
| Dense | 16 units, ReLU |
| Output | 1 unit, Sigmoid (binary classification) |

---

## Training Details

- **Optimizer:** Adam  
- **Loss Function:** Binary Cross-Entropy  
- **Epochs:** 25  
- **Validation Split:** 25% of training data  
- **Train/Test Split:** 80/20 (via `train_test_split`)

### Training Progress

| Epochs | Train Accuracy | Val Accuracy |
|--------|---------------|--------------|
| 10     | 91.01%        | 88.88%       |
| 20     | 94.86%        | 89.37%       |
| 25     | **95.45%**    | **89.86%**   |

---

## Requirements

```
tensorflow
keras
opencv-python (cv2)
numpy
pandas
scikit-learn
```

Install dependencies:

```bash
pip install tensorflow opencv-python numpy pandas scikit-learn
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/Gender-Recognition-System-using-CNN.git
   cd Gender-Recognition-System-using-CNN
   ```

2. **Set up your dataset** — Place your `eye_gender_data` folder and `Training_set.csv` in the expected paths (or update the paths in the script).

3. **Run the script**
   ```bash
   python Eye-Based Gender Classification using CNN.py
   ```

4. **Predict on a new image** — Update the image path near the bottom of the script:
   ```python
   img = cv2.imread("path/to/your/eye_image.jpg")
   ```

---

## Results

- **Test set predictions** matched actual labels correctly on sampled images.
- **External image test:** A new unseen eye image was correctly predicted as `male`.

```
Predicted gender: male
```

---

## Project Structure

```
├── Eye-Based Gender Classification using CNN.py      # Main script
├── README.md                # Project documentation
└── eye_gender_data/
    ├── Training_set.csv
    └── train/
        ├── Image_1.jpg
        ├── Image_2.jpg
        └── ...
```

---

## Notes

- Images are resized to `30×30` pixels and normalised to `[0, 1]` before training.
- Labels are encoded as: `female = 0`, `male = 1`.
- The model uses `sigmoid` activation for binary output; a prediction ≥ 0.5 is classified as **male**.
