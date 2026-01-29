# Armenian Alphabet OCR

This repository contains code and resources for **Armenian alphabet recognition** and classification, including a model and examples.

## 📌 Project Purpose

The goal of this project is to train and evaluate a machine learning model for recognizing Armenian alphabet characters (handwritten). This repository includes code, a pretrained model, and instructions for reproducing training and inference.

## 🚀 Getting Started

### Requirements

- Python 3.8+
- `numpy`, `pandas`, `scikit-learn`, `torch`, `tensorflow` (optional depending on your code)
- Jupyter Notebook (optional)

Install requirements:

```bash
pip install -r requirements.txt
📁 Data Source
The core dataset used for training and evaluation is the Mashtots Dataset v2, hosted on Kaggle.
This dataset contains Armenian handwritten letter images (e.g., 64×64 pixel images in folders by label) for character classification. 

👉 Kaggle dataset (Mashtots Dataset v2):
https://www.kaggle.com/competitions/mashtots-dataset-v2/data 

You must accept the terms and login to Kaggle in order to download the data.

🧠 Your Code Explanation
Below is an outline of your code structure and what each part does.

1. Loading the Dataset
import numpy as np
from pathlib import Path

# Assumes Kaggle data is downloaded under `data/train`
data_dir = Path("data/train")
images = []
labels = []

for letter_folder in data_dir.iterdir():
    label = letter_folder.name
    for img_path in letter_folder.glob("*.png"):
        img = load_image(img_path)  # your custom image loading
        images.append(img)
        labels.append(label)

X = np.array(images)
y = np.array(labels)
This part loads image files from folders in the Kaggle dataset (one folder per Armenian letter) and stores them in arrays (X for images, y for labels).

2. Preprocessing / Train-Validation Split
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
Here you split the data into training and validation sets. This allows you to measure how well your model learns and generalizes.



📦 Model Files
model.pkl — Pickled trained model

Other model checkpoints (if applicable)

🛠️ How to Run
Download the Mashtots Dataset v2 from Kaggle:
https://www.kaggle.com/competitions/mashtots-dataset-v2/data 

Place the downloaded data into data/train/ following the original folder organization.

Run train.py or the included Jupyter Notebook.

Use evaluate.py for testing new images.

📜 License
Add license info as needed — check Kaggle dataset terms and any code licensing you prefer.
