# Parkinson's Disease Detection from Hand-Drawn Spirals and Waves

Binary image classification (healthy vs parkinson) using a CNN from scratch and transfer learning with VGG16 and ResNet50.

## Dataset
[kmader/parkinsons-drawings](https://www.kaggle.com/datasets/kmader/parkinsons-drawings), downloaded automatically with `kagglehub`.

## Pipeline
1. EDA: class balance, image sizes/channels, pixel intensity, corrupt and duplicate checks (including cross-split leakage)
2. Preprocessing: resize to 224x224, augmentation on the training split only
3. Models: CNN from scratch, VGG16 and ResNet50 (frozen head training, then fine-tuning last 20 layers)
4. Evaluation: accuracy, precision, recall, F1, specificity, AUC, confusion matrices, ROC curves, error analysis

## Results
| Model | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|
| CNN | | | | |
| VGG16 | | | | |
| ResNet50 | | | | |

Best model: **<name>**

## Run it
Open the notebook in Colab, set the runtime to GPU, then Run all.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/parkinson-drawings-detection/blob/main/Parkinson_Drawings_Detection.ipynb)

## Limitations
The dataset and test set are small, so results should be read with caution. This is a student project and not a medical diagnostic tool.
