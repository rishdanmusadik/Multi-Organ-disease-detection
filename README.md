# Multi-Organ Disease Detection Using Deep Learning

An academic chest X-ray image classification project developed by **Rishdan Musadik** as part of the **Multi-Organ Disease Detection Using Deep Learning** project during a 2026 Data Science internship at IIIT Kottayam.

This repository focuses on my individual contribution: building a custom Convolutional Neural Network (CNN) for binary classification of chest X-ray images into **Normal** and **Pneumonia** categories.

## Dataset

Recorded image counts from the original Google Colab notebook's data-loader output:

| Split | Images |
| --- | ---: |
| Training | 5,216 |
| Validation | 16 |
| Testing | 624 |
| Total | 5,856 |

The notebook uses folder-based labels: NORMAL = 0 and PNEUMONIA = 1. Dataset provenance and distribution permissions are not documented in the supplied notebook, so the images are not included here.

## Methodology

1. Load the labeled training, validation and test images.
2. Resize to 224 × 224 RGB pixels and rescale pixel values to the 0–1 range.
3. Apply training-only rotation, zoom and horizontal flip augmentation.
4. Build a custom CNN with convolutional and max-pooling layers.
5. Configure training with Adam, binary cross-entropy, batch size 32 and 10 epochs.
6. Evaluate on the test split using accuracy, confusion matrix and classification report.

## Model architecture

| Layer | Configuration |
| --- | --- |
| Input | 224 × 224 × 3 |
| Convolution + max pooling | 32 filters, 3 × 3, ReLU |
| Convolution + max pooling | 64 filters, 3 × 3, ReLU |
| Convolution + max pooling | 128 filters, 3 × 3, ReLU |
| Flatten | Feature vector |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Output | 1 unit, sigmoid |

The original model summary recorded 11,169,089 trainable parameters.

## Evaluation status

The original notebook shows the dataset counts and a partial first-epoch training progress log. It includes code to calculate test accuracy, test loss, confusion matrix and a classification report, but no completed evaluation outputs were saved. **No final accuracy or clinical performance figure is claimed.** The extremely small validation split (16 images) is a limitation.

## Tools

Python, TensorFlow/Keras, NumPy, Matplotlib, Seaborn, scikit-learn and Google Colab.

## How to use

1. Open `Pneumonia.ipynb` in Google Colab or Jupyter.
2. If using Colab, a GPU runtime is recommended for training.
3. Obtain your own authorized dataset and organize it in the following structure:

```text
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

4. Set `DATASET_ROOT` in the notebook to the correct directory. If using Google Drive, optionally mount your own drive first.
5. Install missing dependencies from `requirements.txt` if necessary.
6. Run the notebook cells in order only if you want to train/evaluate the model. No trained model weights are included.

## Limitations

- Academic research prototype only; not a clinically validated diagnostic system.
- The dataset's representativeness, patient-level separation and external validation are not established by the notebook.
- Original augmentation and architecture are retained. Their suitability for clinical deployment has not been established.
- No private Drive inventory, patient images, trained weights or final accuracy claims are published.

**Author:** Rishdan Musadik  
**Institutional context:** IIIT Kottayam skill development certification-cum-internship in Data Science, 2026.  
**Project:** Multi-Organ Disease Detection Using Deep Learning (individual pneumonia module).
