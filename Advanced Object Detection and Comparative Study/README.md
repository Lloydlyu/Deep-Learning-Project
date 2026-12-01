# VisDrone Object Detection with YOLO26n and YOLOv10n

For CMPE 401 Instructor-defined Project 1, I fine-tuned object detectors on aerial images from VisDrone Task 1, then trained and evaluated YOLO26n at 640 and 960 pixels to see whether larger inputs helped detect small objects in crowded scenes. In a separate experiment, I compared YOLO26n and YOLOv10n at 640 pixels.

On the held-out test-dev split, YOLO26n scored **0.2026 mAP50–95** at 960 pixels, up from **0.1515** at the 640-pixel baseline. Under the T4 evaluation, model inference time rose from **2.8 to 4.9 ms per image** at the higher resolution.

## 1. Dataset

This project uses **Task 1: Object Detection in Images** from the [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset). The images contain ten evaluated object classes, including pedestrians, bicycles, and vehicles.

| Split | Images | Purpose |
| --- | ---: | --- |
| Train | 6,471 | Fine-tune the models |
| Validation | 548 | Monitor training, compare configurations, and select the final model |
| Test-dev | 1,610 | Evaluate the three saved models after training |
| Test-challenge | 1,580 | Generate predictions for the Challenge submission |

The notebook converts VisDrone's pixel coordinates into normalized YOLO bounding boxes, skips ignored annotations, and maps the ten evaluated categories to IDs 0–9. It checks that images and labels have matching filenames, then redraws a sample of the converted boxes to verify their positions.

## 2. Models and Experimental Design

| Experiment | Pretrained weights | Input size | Purpose |
| --- | --- | ---: | --- |
| `E0_yolo26n_640` | `yolo26n.pt` | 640 | Establish the baseline |
| `E1_yolo26n_960` | `yolo26n.pt` | 960 | Test the effect of higher input resolution |
| `E2_yolov10n_640` | `yolov10n.pt` | 640 | Compare model versions at the baseline resolution |

All three experiments used the same training and validation splits, 50 epochs, a batch size of 8, AdamW with an initial learning rate of 0.001, cosine learning-rate scheduling, and seed 42. The runs used Ultralytics 8.4.220 on a Google Colab Tesla T4.

E0 and E1 start from the same pretrained checkpoint. The change from 640 to 960 applies to both training and evaluation, so the comparison measures the effect of the complete higher-resolution configuration. E0 and E2 use the same input size and training settings to compare model versions. E1 resumed from a saved checkpoint after epoch 27 and finished at epoch 50.

## 3. Reproduce the Experiments in Google Colab

1. Open [yolo_project.ipynb](notebook/yolo_project.ipynb) in [Google Colab](https://colab.research.google.com/). Select an NVIDIA GPU under **Runtime → Change runtime type**. Run the GPU check and the setup cell that installs `ultralytics==8.4.220`.
2. Download `VisDrone2019-DET-train.zip`, `VisDrone2019-DET-val.zip`, `VisDrone2019-DET-test-dev.zip`, and `VisDrone2019-DET-test-challenge.zip` from the [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset). Put the archives in the same Google Drive folder. Edit `dataset_dir` in **Connect Google Drive** to match that folder.
3. Run the data preparation sections through `Dataset configuration check passed.` The notebook extracts the archives to Colab's temporary disk and generates `/content/visdrone/yolo/data.yaml`.
4. Run the GPU smoke test, then train and evaluate E0, E1, and E2 in order. The notebook saves each experiment's configuration, epoch log, and `best.pt` under `MyDrive/CMPE401/runs/`.
5. Run **Evaluate All Three Models on VisDrone Test-Dev**. Every model is evaluated at its own input size. The comparison uses the same evaluation batch size of 16, minimum confidence of 0.001, postprocessing IoU threshold of 0.70, and `max_det=902`.
6. Run **Select the Final Model and Export VisDrone Challenge Predictions** to produce the Challenge ZIP.

### 3.1 Resume After a Colab Disconnect


In a fresh Colab session, run the notebook one cell at a time. If the 960-pixel training run finishes normally, skip the recovery cell that contains `YOLO(str(last_checkpoint))` and continue to the validation comparison.

If Colab disconnects during training, reconnect to a GPU, mount Google Drive, and rerun data preparation if the temporary files are gone. Set `last_checkpoint` to the path of the interrupted run's `weights/last.pt` on Google Drive, then run the recovery cell to continue training.

## 4. Results and Analysis

### 4.1 Baseline Learning Curves

![Training and validation losses and validation mAP for YOLO26n at 640](results/baseline_learning_curves.png)

The baseline's validation mAP50–95 rose from **0.0781** at epoch 1 to **0.1776** at epoch 40 and was **0.1764** at epoch 50 in the training log. Training and validation losses generally decreased. After epoch 40, training box loss continued to fall while validation box loss stayed near **1.99**. The late plateau suggests diminishing returns, with little evidence of sustained overfitting.

The baseline has about **2.51 million parameters** and was trained on **6,471 images**. The remaining errors leave room for underfitting, although the experiments do not isolate model capacity or dataset size. Increasing input resolution tested one specific hypothesis: retaining more image detail could help with distant objects.

### 4.2 Validation and Model Selection

| Model | Validation mAP50–95 |
| --- | ---: |
| YOLO26n 640 | 0.178250 |
| **YOLO26n 960** | **0.249517** |
| YOLOv10n 640 | 0.173495 |
| YOLO26n with reduced scale augmentation | 0.247187 |

These values come from reevaluating each saved `best.pt` on the validation set. Moving from 640 to 960 improved validation mAP50–95 by **7.13 percentage points**. The [resolution comparison](results/val_resolution_comparison.csv) and [model version comparison](results/val_model_comparison_640.csv) contain the full validation metrics.

### 4.3 Held-Out Test-Dev Results

| Experiment | Model | Input size | Precision | Recall | mAP50 | mAP50–95 | T4 inference (ms/image) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | YOLO26n baseline | 640 | 0.3956 | 0.3052 | 0.2738 | 0.1515 | 2.8 |
| **E1** | **YOLO26n** | **960** | **0.4754** | **0.3732** | **0.3580** | **0.2026** | **4.9** |
| E2 | YOLOv10n | 640 | 0.3742 | 0.2969 | 0.2628 | 0.1466 | 2.7 |
| E3 | YOLO26n with reduced scale augmentation | 960 | 0.4650 | 0.3731 | 0.3489 | 0.1983 | 4.8 |

On test-dev, YOLO26n at 960 improved mAP50–95 by **5.11 percentage points** and recall by **6.80 percentage points** over the 640 baseline. At 640, YOLO26n led YOLOv10n by **0.49 percentage points** in mAP50–95. The version comparison uses one run per configuration with a single seed.

The higher resolution increased model inference time from **2.8 to 4.9 ms per image** in the T4 evaluation log. The [runtime table](results/test_dev_runtime.csv) records preprocessing and postprocessing separately. The measured accuracy and recall gains justified choosing the higher-resolution configuration for the Challenge.

The [per-class results](results/test_dev_per_class.csv) show that pedestrian AP50–95 increased from **0.0838 to 0.131**, and bicycle AP50–95 increased from **0.0251 to 0.0551**. These are class-level results. AP by object size was outside the scope of this experiment.

In the [side-by-side validation examples](results/val_resolution_examples.png), both models use the same three images and a display confidence threshold of 0.25. In `0000283_00401_d_0000676.jpg`, the 960 model shows a prediction near the small person at the bottom of the highway median where the 640 view has no visible box.

See the [test-dev comparison CSV](results/test_dev_comparison.csv) and the normalized confusion matrices for [YOLO26n 640](results/test_dev_confusions/E0_yolo26n_640.png), [YOLO26n 960](results/test_dev_confusions/E1_yolo26n_960.png), and [YOLOv10n 640](results/test_dev_confusions/E2_yolov10n_640.png).
## VisDrone Test-Challenge

YOLO26n at 960 was selected because it had the highest validation mAP50–95. The model's `best.pt` generated `E1_yolo26n_960_test_challenge.zip` under `MyDrive/CMPE401/submissions/`.

The archive was checked against all **1,580** official challenge image filenames. It contains one matching `.txt` file per image at the ZIP root. Each prediction uses original image pixel coordinates, a confidence score, and a VisDrone category ID, following the [official submission format](https://aiskyeye.com/evaluate/results-format-2024/).

The challenge labels are unavailable publicly. The tables above report Ultralytics metrics from validation and test-dev. The course evaluation determines the official Challenge score and class ranking.

## 5. Repository Contents

| Path | Contents |
| --- | --- |
| [yolo_project.ipynb](notebook/yolo_project.ipynb) | Source code for preprocessing, training, evaluation, and Challenge export |
| [results/](results/) | Run configurations, epoch logs, comparison tables, per-class results, timing, and figures |
| `README.md` | Project overview, reproduction instructions, and experiment analysis |
| `discussion.md` | discussion on tasks and results from project instruction PDF  |

The Colab steps reproduce the trained checkpoints and save them to Google Drive. The original data is available from the [VisDrone maintainers](https://github.com/VisDrone/VisDrone-Dataset).
