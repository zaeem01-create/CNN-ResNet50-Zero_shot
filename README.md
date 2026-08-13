# Chest X-Ray Classification: Custom CNN vs ResNet50 vs BiomedCLIP

A small computer-vision project comparing three different approaches to **Normal vs Pneumonia chest X-ray classification**:

- **Custom CNN** — trained from scratch
- **ResNet50 Transfer Learning** — ImageNet-pretrained ResNet50 with a frozen backbone
- **BiomedCLIP Zero-Shot** — no training on this chest X-ray dataset; classification is based on image-text similarity

The main goal is not just to get a high accuracy number. It is to see how a simple CNN, transfer learning, and a zero-shot medical vision-language model behave when they are evaluated on the **same held-out test set**.

> **Note:** This is an educational/portfolio experiment, not a medical diagnostic system.

---

## 1. Project overview

Chest X-rays can contain visual patterns associated with pneumonia, but different modeling strategies can learn those patterns in very different ways.

This project compares:

### Custom CNN

A compact convolutional neural network is trained from scratch. It has three convolutional layers followed by pooling, global average pooling, and a small dense classification head.

This is the baseline: there are no pretrained visual features.

### ResNet50 Transfer Learning

ResNet50 starts with ImageNet-pretrained weights. The ResNet50 backbone is frozen and only a new classification head is trained on the Normal/Pneumonia training data.

This tests whether a strong pretrained image representation can outperform a small CNN trained from scratch.

### BiomedCLIP Zero-Shot

BiomedCLIP is used without training or fine-tuning on this dataset. Each test image is compared with two text prompts:

- `a chest X-ray showing normal lungs`
- `a chest X-ray showing pneumonia`

This is a zero-shot experiment, so it answers a different question from the two supervised models: how useful is an already-trained medical vision-language model when no task-specific training is performed?

---

## 2. Dataset and split

The project uses the Normal and Pneumonia images from the Mendeley chest X-ray dataset.

For this binary experiment:

- **1,525 Normal images**
- **1,525 Pneumonia images**
- **3,050 images in total**

The COVID class is not used.

The split is stratified and is created once in `01_data_prep.ipynb`:

| Split | Total | Normal | Pneumonia |
|---|---:|---:|---:|
| Training | 2,196 | 1,098 | 1,098 |
| Validation | 244 | 122 | 122 |
| Test | 610 | 305 | 305 |

The final test set is kept separate from training and validation. All three models use this same 610-image test set.

### Dataset source

Mendeley Data: `https://data.mendeley.com/datasets/jctsfj2sfn/1`

---

## 3. Notebooks

Run the notebooks in this order:

```text
01_data_prep.ipynb
        ↓
02_custom_cnn.ipynb
        ↓
03_resnet50_transfer_learning.ipynb
        ↓
04_zero_shot_biomedclip.ipynb
        ↓
05_model_comparison.ipynb
```

### `01_data_prep.ipynb`

Downloads the source archive, creates the stratified split, copies the images into a shared Google Drive directory, and saves `manifest.csv`.

### `02_custom_cnn.ipynb`

Trains the CNN from scratch and saves its predictions, metrics, confusion matrix, and Keras model.

### `03_resnet50_transfer_learning.ipynb`

Loads ImageNet-pretrained ResNet50, freezes the backbone, trains the classification head, and saves the evaluation results.

### `04_zero_shot_biomedclip.ipynb`

Runs BiomedCLIP directly on the test images using the two class prompts. No training images are passed to the model.

### `05_model_comparison.ipynb`

Loads the saved results and creates:

- side-by-side metric plots
- ROC curves
- training/inference comparison
- confusion matrices
- the final CSV comparison table

---

## 4. Results

The results below come from the saved `final_model_comparison.csv`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Custom CNN** | 0.9148 | 0.9600 | 0.8656 | 0.9103 | 0.9245 |
| **ResNet50 Transfer Learning** | **0.9410** | **1.0000** | **0.8820** | **0.9373** | **0.9710** |
| **BiomedCLIP Zero-Shot** | 0.6689 | 0.7877 | 0.4623 | 0.5826 | 0.8099 |

### What stands out

**ResNet50 is the strongest model in this experiment.** It has the highest accuracy, recall, F1, and ROC-AUC. Its precision is also 1.00 on the test set, meaning none of the images predicted as Pneumonia were actually Normal.

The **Custom CNN is a strong baseline**. Its accuracy is about 91.5% and its F1 score is about 0.91. It is clearly behind ResNet50, but it performs much better than the zero-shot approach.

**BiomedCLIP is much weaker for this particular setup.** It reaches about 66.9% accuracy and a 0.58 F1 score. Its ROC-AUC of about 0.81 shows that the model still has useful signal, but the two simple text prompts are not enough to match the supervised models on this test set.

---

## 5. Confusion matrix analysis

The test-set confusion matrices are:

### Custom CNN

```text
                 Predicted
                 Normal  Pneumonia

Actual Normal       294       11
       Pneumonia     41      264
```

The CNN correctly identifies most Normal images and most Pneumonia images. It produces 11 false positives and misses 41 Pneumonia cases.

### ResNet50 Transfer Learning

```text
                 Predicted
                 Normal  Pneumonia

Actual Normal       305        0
       Pneumonia     36      269
```

This is the cleanest confusion matrix of the three. ResNet50 produces no false positives on this test set and correctly detects 269 of the 305 Pneumonia images.

### BiomedCLIP Zero-Shot

```text
                 Predicted
                 Normal  Pneumonia

Actual Normal       267       38
       Pneumonia    164      141
```

The main problem is missed Pneumonia cases. BiomedCLIP predicts 164 Pneumonia images as Normal, which explains its low recall of about 46.2%.

---

## 6. ROC-AUC comparison

The ROC-AUC values are:

- **ResNet50:** 0.971
- **Custom CNN:** 0.924
- **BiomedCLIP:** 0.810

ResNet50 has the best separation between the Normal and Pneumonia classes across different classification thresholds.

The ROC curves are calculated from predictions on the same held-out test set, so the comparison is directly aligned across the three models.

---

## 7. Training and inference cost

The recorded times from the experiment were:

| Model | Training time | Test inference time | Parameters |
|---|---:|---:|---:|
| Custom CNN | 1,806.26 s | 175.44 s | 109,889 |
| ResNet50 Transfer Learning | 970.67 s | 283.15 s | 23,850,113 |
| BiomedCLIP Zero-Shot | 0 s | 248.46 s | 195,902,721 |

A few things are worth noting:

- The Custom CNN has by far the smallest number of parameters.
- ResNet50 trained faster in this run despite having many more parameters, largely because its ImageNet features were frozen and only the classification head was trained.
- BiomedCLIP has no task-specific training time, but it is much larger than the CNN and ResNet50 and still requires substantial inference time.
- Training and inference times depend on the Colab hardware and runtime, so they should be treated as measurements from this run rather than universal benchmarks.

---

## 8. Why the comparison is useful

The three models represent three different levels of supervision:

```text
Custom CNN
    ↓
Learns everything from this dataset

ResNet50 Transfer Learning
    ↓
Starts with general visual features
and learns the task-specific classifier

BiomedCLIP Zero-Shot
    ↓
Uses an existing medical vision-language model
without task-specific training
```

This makes the project more interesting than simply comparing three classifiers. The experiment shows the trade-off between:

- training from scratch
- reusing pretrained visual features
- using a pretrained medical model without supervised training

In this particular experiment, transfer learning gives the best balance of predictive performance.

---

## 9. Important limitations

This project should not be treated as evidence that the models are ready for clinical use.

Some important limitations are:

1. **The dataset is relatively small for deep learning.** Only 3,050 images are used in the binary experiment.
2. **The models are evaluated on one held-out split.** A different split or external dataset could produce different results.
3. **BiomedCLIP is evaluated with only two prompts.** Prompt wording can affect zero-shot performance.
4. **ResNet50 uses ImageNet pretraining rather than chest-X-ray-specific supervised pretraining.**
5. **No external validation set is used.** Performance on images from another hospital, scanner, or patient population is unknown.
6. **The experiment is binary.** The COVID images from the source dataset are intentionally excluded.
7. **Accuracy alone is not enough for a medical classification problem.** Recall, precision, F1, ROC-AUC, and the actual error counts are also important.

---

## 10. Reproducing the project

The notebooks are designed for Google Colab and use Google Drive for persistent storage.

Install the packages with:

```bash
pip install -r requirements.txt
```

The BiomedCLIP notebook pins:

```text
transformers==4.44.2
```

because that version is used by the notebook for compatibility with the selected BiomedCLIP checkpoint.

After mounting Google Drive, run the notebooks in order. The first notebook creates:

```text
MyDrive/
└── xray_portfolio/
    ├── xray_portfolio_dataset/
    │   ├── train/
    │   ├── validation/
    │   ├── test/
    │   └── manifest.csv
    └── results/
```

The model notebooks then add their prediction files, metric CSVs, and saved models to `results/`.

---

## 11. Project structure

```text
chest-xray-model-comparison/
│
├── 01_data_prep.ipynb
├── 02_custom_cnn.ipynb
├── 03_resnet50_transfer_learning.ipynb
├── 04_zero_shot_biomedclip.ipynb
├── 05_model_comparison.ipynb
├── requirements.txt
└── README.md
```

---

## 12. Final takeaway

For this Normal vs Pneumonia experiment, **ResNet50 Transfer Learning performs best overall**.

The Custom CNN is a good lightweight baseline and still gives strong results. BiomedCLIP is interesting because it works without task-specific training, but with the two prompts used here it falls well behind the supervised models, especially on Pneumonia recall.

The most useful result is therefore not simply that one model has the highest accuracy. The comparison shows how much performance changes when moving from a small model trained from scratch, to transfer learning, and finally to zero-shot medical vision-language inference.
