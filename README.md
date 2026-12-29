# Indian Sign Language Greetings Recognition

Signer-independent recognition of nine isolated Indian Sign Language (ISL) greetings from video, using MediaPipe landmarks, MobileNetV2 and recurrent networks, with a TensorFlow Lite model and a Streamlit demo.



## Overview

The goal is to classify a short video of a signer into one of nine greetings. The project compares several model families under a strict **leave-one-signer-out** protocol, so every reported score measures performance on people the model has never seen.

**Best model:** a two-layer LSTM on engineered MediaPipe pose and hand features, with **76.3% accuracy (±2.2 across five seeds)** on unseen signers. Its quantized TensorFlow Lite version is 204 KB.

**Scope:** isolated sign recognition only, not continuous sentence-level translation.

## Dataset

[Indian Sign Language Greetings Video Dataset](https://www.kaggle.com/datasets/manojkumarcs28/indian-sign-language-greetings-video-dataset) on Kaggle, which is part of the INCLUDE dataset.

| Item | Value |
| --- | --- |
| Classes | alright, good afternoon, good evening, good morning, good night, hello, how are you, pleased, thank you |
| Videos | 108 |
| Signers | 6 (identified manually, see `data/splits.csv` format below) |
| Per signer | 2 videos of each sign |

The dataset is not included in this repository. Download it from Kaggle and check its licence before reuse.

## Method

1. **Detection:** MediaPipe Pose and Hand Landmarker on every frame.
2. **Trimming:** resting frames before and after the sign are removed using wrist height.
3. **Sampling:** 16 frames sampled uniformly from the signing segment.
4. **Representations:**
   - Landmarks: 2 hands × 21 points plus 7 pose points, centred on the shoulders and scaled by shoulder width.
   - Full-body crops: 128 × 128 pixels.
   - Hand crops: 96 × 96 pixels per hand, located from pose wrist points.
5. **Classification:** recurrent network (LSTM or GRU) with a 9-way softmax.

### Landmark features (v2)

Shoulder-relative positions, hand shape (points relative to each wrist, normalised by hand size), frame-to-frame velocity, and detection flags, 282 values per frame. Missing hand frames are filled from the nearest detected frame.

### Evaluation protocol

Six folds, one per signer. In each fold, one signer is the test set, the next signer is the validation set for early stopping, and the other four signers form the training set. Augmentation is applied to training data only. Chance level is 11.1%.

## Results

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| **Landmark-LSTM v2 (5 seeds)** | **76.3% ± 2.2** | n/a |
| Hand-crop MobileNetV2-LSTM (5 seeds) | 67.8% ± 2.2 | 62.8% |
| Hand-crop MobileNetV2-GRU (5 seeds) | 65.0% ± 2.7 | 60.3% |
| MobileNetV2-LSTM, per-video centred (1 run) | 59.3% ± 14.9 | 52.3% |
| MobileNetV2-GRU, per-video centred (1 run) | 46.3% ± 21.9 | 41.4% |
| Landmark-LSTM v1, raw landmarks (1 run) | 57.4% ± 12.7 | 52.9% |

For five-seed rows, ± is the standard deviation of the seed means. For single runs, ± is the standard deviation across the six test signers.

### Key findings

- **Frozen image features encode the signer, not the sign.** A simple classifier identified the signer from the MobileNetV2 features with 100% accuracy. Subtracting each video's mean feature vector, and then using hand crops, is what made the image models usable.
- **Feature engineering mattered most for landmarks.** Adding hand shape, velocity, gap filling and detection flags took the landmark model from 57.4% to about 76%.
- **Signer variation is large.** Per-signer accuracy of the landmark model ranges from 41% to 96%, much more than the variation between random seeds.
- **Hand detection failed for one signer.** MediaPipe found one signer's left hand in only about 12% of frames. Hand crops located from pose points handled this signer better, so the two representations fail on different people.
- **Confusable signs:** good morning, good evening and good night are often mixed up.

### TensorFlow Lite

Evaluated on one fold (18 videos):

| Version | Size | Time per clip (model only) | Accuracy |
| --- | --- | --- | --- |
| Keras | n/a | n/a | 83.3% |
| TFLite float | 490 KB | 0.5 ms | 83.3% |
| TFLite quantized | 204 KB | 0.3 ms | 83.3% |

Predictions were identical across all three. Timings exclude MediaPipe landmark extraction, which dominates real-time latency. LSTM layers are unrolled for export, because the CuDNN kernel used for GPU training cannot be converted to TFLite.

## Repository structure

```
.
├── app.py                  # Streamlit demo
├── models/
│   ├── landmark_lstm_q.tflite
│   ├── classes.json
│   ├── hand.task           # MediaPipe hand model
│   └── pose.task           # MediaPipe pose model
├── notebooks/              # Colab notebooks: preprocessing, training, evaluation, export
├── report/                 # Project report
├── requirements.txt
└── README.md
```

### Requirements

```
streamlit
mediapipe
opencv-python
numpy
tensorflow
```

## Reproducing the experiments

1. Download the dataset from Kaggle and place it in Google Drive.
2. Open the notebooks in Google Colab (a T4 GPU is recommended for the image models).
3. Run, in order: data exploration and signer labelling, preprocessing, the model notebooks, and the export notebook.
4. Signer labels are stored in a `splits.csv` file with columns `path`, `label`, `signer` and related metadata, created during exploration.

## Limitations

- Small dataset: 108 videos, 6 signers, 9 signs. Results may not transfer to other signers, cameras or vocabularies.
- With 18 test videos per fold, one error changes a fold's accuracy by about 5.6 points.
- Some preprocessing and feature choices were made after viewing test-signer results, so reported numbers are somewhat optimistic. All variants tried are reported above, including the ones that failed.
- Hand detection fails for one signer, which affects the landmark model.
- The TFLite comparison covers a single fold, and the demo has not been evaluated with new users.
- MobileNetV2 fine-tuning was not attempted, because the training set is very small.

## Future work

- More signers and more videos per sign, with varied backgrounds and cameras.
- Combining the landmark and hand-crop models.
- Fine-tuning the image backbone once more data is available.
- Continuous sign recognition.

## Acknowledgements

- Dataset: Kaggle Indian Sign Language Greetings Video Dataset, derived from INCLUDE (AI4Bharat).
- [MediaPipe](https://developers.google.com/mediapipe), [TensorFlow](https://www.tensorflow.org/) and [Streamlit](https://streamlit.io/).

## Link 
https://indiansignlanguageclassification.streamlit.app/

## Author

Sonal, AI & ML Engineering, BMS College of Engineering · [GitHub](https://github.com/SonalK0206)
