# Experimental Discussion

## Part I – Baseline Model

I fine-tuned YOLO26n on VisDrone Task 1, Object Detection in Images. The baseline run, `E0_yolo26n_640`, started from the pretrained `yolo26n.pt` checkpoint. I used this run as the reference for the 960-pixel resolution experiment and the comparison with YOLOv10n.

### Training Setup

| Setting | Value |
| --- | --- |
| Training and validation data | 6,471 training images and 548 validation images |
| Detection classes | 10 |
| Input size | 640 pixels |
| Training duration | 50 epochs |
| Training batch size | 8 |
| Optimizer | AdamW |
| Initial learning rate | 0.001, with cosine decay |
| Random seed | 42 |
| Training hardware | NVIDIA Tesla T4 on Google Colab |

[Full baseline configuration](results/E0_yolo26n_640/args.yaml)

### Training and Validation Loss Curves

The first three panels pair the training and validation curves for bounding-box regression, classification, and L1 loss. The fourth panel tracks validation mAP50–95 over the 50 training epochs.

![YOLO26n baseline training and validation loss curves and validation mAP50–95](results/baseline_learning_curves.png)

[Per-epoch training log](results/E0_yolo26n_640/results.csv)

### Baseline Validation Results

After training, I loaded the saved `best.pt` checkpoint and evaluated it on all 548 validation images at 640 pixels.

| Model | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n at 640 | 42.86% | 33.48% | 32.12% | 17.82% |

[Saved validation metrics](results/E0_yolo26n_640/val_metrics.csv)


## Part II – Loss Curve and Fitting Analysis

I analyzed the YOLO26n baseline at 640 pixels using the paired training and validation loss curves in Part I. The table below reports selected epochs from the training log. The mAP column comes from validation during training. Part I reports a separate evaluation of the saved `best.pt` checkpoint.

| Epoch | Train box loss | Val box loss | Train class loss | Val class loss | Train L1 loss | Val L1 loss | Logged val mAP50–95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.546 | 2.348 | 2.339 | 2.363 | 0.00375 | 0.00453 | 7.81% |
| 20 | 2.177 | 2.046 | 1.589 | 1.538 | 0.00284 | 0.00360 | 15.90% |
| 40 | 2.097 | 1.989 | 1.468 | 1.458 | 0.00264 | 0.00346 | 17.76% |
| 50 | 2.001 | 1.994 | 1.404 | 1.461 | 0.00266 | 0.00346 | 17.64% |

[Learning curves](results/baseline_learning_curves.png) · [Per-epoch training log](results/E0_yolo26n_640/results.csv)

### Convergence

Most of the validation improvement occurred early. Validation mAP50–95 rose from 7.81% at epoch 1 to 15.90% at epoch 20, then improved more slowly to a peak of 17.76% at epoch 40. From epoch 40 to epoch 50, validation box and classification loss changed little, and validation L1 loss was unchanged to the precision shown in the log. Together, these trends indicate that validation performance was approaching a plateau under the 50-epoch training schedule.

### Overfitting

After epoch 40, training box loss fell from 2.097 to 2.001 and training classification loss fell from 1.468 to 1.404. Over the same period, both validation losses rose slightly, and validation mAP50–95 ended 0.12 percentage points below its peak. This pattern is consistent with mild late overfitting. Mosaic augmentation was also disabled for the final ten epochs, which changed the training inputs and complicates interpretation of the loss gap. The small changes in the validation curves provide little evidence of sustained overfitting. [Baseline training configuration](results/E0_yolo26n_640/args.yaml)

### Underfitting, Dataset Size, and Model Capacity

The baseline used approximately 2.51 million trainable parameters and 6,471 training images across 10 classes. The validation split contained 38,759 annotated objects across 548 images, averaging about 71 objects per image. Dense scenes can place many small objects close together, and resizing to 640 pixels can make individual objects difficult to distinguish. These conditions help explain why detection remained difficult despite the number of training images.

Training box and classification losses were still decreasing at epoch 50, so further optimization might have reduced training error. The curves leave underfitting open as a possibility, but they cannot determine whether model capacity, training data volume, or input resolution was the main limitation. I therefore tested a larger input resolution while keeping the YOLO26n architecture and dataset fixed. A separate comparison with a larger model or different training-set sizes would help isolate the effects of capacity and data volume.


## Part III – Structured Experimental Design

I want to check whether YOLO26n could detect more objects in VisDrone images if I gave it a larger input. Many objects in these images are small, so some of their details can be lost when the image is resized to 640 pixels. I expect that increasing the input size to 960 would help the model detect more of them.

### Experimental Settings

The only planned change was `imgsz`. The baseline (`E0_yolo26n_640`) used 640 pixels for both training and evaluation, while the second run (`E1_yolo26n_960`) used 960 pixels for both. I started each run from the same pretrained `yolo26n.pt` checkpoint.

| Setting | Value used in both runs |
| --- | --- |
| Training and validation splits | 6,471 training images and the same 548 validation images |
| Training schedule | 50 epochs, batch size 8 |
| Optimizer and learning rate | AdamW, initial learning rate of 0.001, cosine decay |
| Data augmentation | Same settings, with mosaic disabled for the last 10 epochs |
| Random seed | 42 |
| Hardware | NVIDIA Tesla T4 on Google Colab |
| Evaluation settings | Batch size 16, `conf=0.001`, `iou=0.70`, `max_det=902` |

The 960 run was interrupted after epoch 27. I resumed it from the saved `last.pt` checkpoint at epoch 28 and completed the planned 50 epochs. [640 configuration](results/E0_yolo26n_640/args.yaml) · [960 configuration](results/E1_yolo26n_960/args.yaml) · [960 training log](results/E1_yolo26n_960/results.csv)

### Validation Results

I evaluated the saved `best.pt` checkpoint from each run on the same validation split.

| Experiment | Input size | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 – YOLO26n baseline | 640 | 42.86% | 33.48% | 32.12% | 17.82% |
| E1 – YOLO26n at higher resolution | 960 | 52.97% | 41.48% | 42.65% | 24.95% |

[Saved validation comparison](results/val_resolution_comparison.csv)

### Analysis

The 960 run performed better on all four validation metrics. The main result was a **7.13 percentage-point increase in mAP50–95**, from 17.82% to 24.95%. Recall also increased by **8.00 percentage points**, and precision improved at the same time. This suggests that the higher-resolution configuration found more of the annotated objects while also making a greater share of correct detections.

These results support using 960 pixels for this dataset. Since I increased the resolution during both training and evaluation, the experiment measures their combined effect. A separate experiment would be needed to find out how much of the gain comes from each stage.


## Part IV – Iterative Model Improvement

### Baseline and Experimental Settings

I started with the YOLO26n baseline at 640 pixels. Its validation recall was 33.48%, so I still could improve how many annotated objects the model detected. I kept the same pretrained checkpoint, training data, and 50-epoch training schedule described in Part III.

### Controlled Modification

I increased the input size from 640 to 960 pixels for both training and evaluation. My reasoning was that small objects would occupy more pixels after resizing, giving the same model more detail to work with. The YOLO26n architecture and number of parameters stayed the same.

### Evaluation on Test-Dev

I evaluated the saved `best.pt` from each run on the same 1,610 test-dev images. Each model used its own input size, with the other evaluation settings held constant.

| Experiment | Input size | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0 – YOLO26n baseline | 640 | 39.56% | 30.52% | 27.38% | 15.15% |
| E1 – YOLO26n at higher resolution | 960 | 47.54% | 37.32% | 35.80% | 20.26% |

[Saved test-dev results](results/test_dev_comparison.csv)

### Analysis and Cost

The improvement on validation carried over to test-dev. The 960 model gained **5.11 percentage points in mAP50–95** and **6.80 points in recall**. Pedestrian AP50–95 rose from 8.38% to 13.10%, and bicycle AP50–95 rose from 2.51% to 5.51%. In one of the side-by-side validation examples, the 960 model drew a box around a small person near the highway median, while the 640 model showed no box there at the same confidence threshold. The example shows how the higher resolution can help in a crowded scene. The per-class results include objects of different sizes, so they do not tell me how much of the gain came specifically from small objects. [Per-class results](results/test_dev_per_class.csv) · ![Side-by-side predictions](results/val_resolution_examples.png)

| Cost on the Colab Tesla T4 | 640 pixels | 960 pixels |
| --- | ---: | ---: |
| Logged training and validation time | 2.47 h | 3.77 h |
| Test-dev inference time per image | 2.8 ms | 4.9 ms |

The 960 run took about 1.3 hours longer. Its total combines both training sessions and excludes the time between them. The per-image timings are from the inference stage of the batched test-dev evaluation and exclude preprocessing and postprocessing. [640 training log](results/E0_yolo26n_640/results.csv) · [960 training log](results/E1_yolo26n_960/results.csv) · [Test-dev timings](results/test_dev_runtime.csv)

### Follow-Up Experiment on Scale Augmentation

After testing the 960-pixel input size, I wanted to see whether reducing random scaling during training would help YOLO26n detect more small objects. I kept the same pretrained weights, input size, and training schedule. The only planned change was reducing `scale` from `0.50` in E1 to `0.25` in E3.

| Split | Experiment | Scale | Precision | Recall | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation | E1 – YOLO26n at 960 | 0.50 | 52.97% | 41.48% | 42.65% | 24.95% |
| Validation | E3 – YOLO26n at 960 | 0.25 | 53.26% | 40.80% | 42.05% | 24.72% |
| Test-dev | E1 – YOLO26n at 960 | 0.50 | 47.54% | 37.32% | 35.80% | 20.26% |
| Test-dev | E3 – YOLO26n at 960 | 0.25 | 46.50% | 37.31% | 34.89% | 19.83% |

E3 had slightly higher precision on validation, but its recall was lower and its mAP50–95 dropped by 0.23 percentage points. On test-dev, recall was almost identical, while precision fell by 1.04 points and mAP50–95 fell by 0.43 points. The narrower scaling range did not produce the improvement in recall I expected. I kept E1 because it had the higher validation mAP50–95, which was my model selection metric.
[E3 training settings](results/E3_yolo26n_960_scale025/args.yaml) · [E3 training log](results/E3_yolo26n_960_scale025/results.csv) · [E3 training curves](results/E3_yolo26n_960_scale025/results.png) · [E3 validation metrics](results/E3_yolo26n_960_scale025/val_metrics.csv) · [Four-model test-dev results](results/test_dev_comparison_all_4.csv)

### Confidence Threshold for E1 Predictions

I used the YOLO26n 960 checkpoint to compare three confidence thresholds on the validation set. The table shows the mean precision and recall from the validation curves at each threshold.

| Confidence threshold | Precision | Recall |
| ---: | ---: | ---: |
| 0.25 | 57.36% | 39.06% |
| 0.35 | 67.53% | 32.22% |
| 0.55 | 81.51% | 20.73% |

I chose `0.35` for the E1 prediction examples. Compared with `0.25`, it raised precision by about 10 percentage points while keeping recall above 30%. At `0.55`, precision reached 81.51%, but recall dropped to 20.73%. Since I wanted the examples to show how the model handles small objects in crowded scenes, `0.35` gave a better balance between reducing false detections and keeping useful predictions.

For the test-dev evaluation and test-challenge export, I used the original minimum confidence threshold of `0.001`. On test-dev, this gave all models the same evaluation setting and allowed AP to be calculated over a wider range of confidence scores. For test-challenge, the low cutoff preserved lower-confidence detections for confidence-ranked scoring. Some of those boxes may still match real objects, so filtering them out at `0.35` before scoring could reduce recall.

![E1 predictions on the same three validation images at confidence thresholds of 0.25, 0.35, and 0.55](results/E1_yolo26n_960/val_confidence_examples.png)

### Conclusion

I selected YOLO26n at 960 pixels for the test-challenge because it had the highest validation mAP50–95 of my runs. The test-dev results gave me more confidence in that choice because both recall and mAP50–95 improved on a separate split. For this project, I considered the accuracy gain worth the extra training and inference time.



## Part V – Multi-Version YOLO Comparison

I compared YOLO26n (`E0_yolo26n_640`) with YOLOv10n (`E2_yolov10n_640`) at the same input size of 640 pixels. Both runs used the same VisDrone splits, training settings, and evaluation settings. Each model started from its own pretrained weights, `yolo26n.pt` or `yolov10n.pt`. The optional task asks for a comparison with at least one other YOLO version, so this comparison with YOLOv10n meets that requirement.

### Validation and Test-Dev Results

| Split | Model | Precision | Recall | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | YOLO26n | 42.86% | 33.48% | 32.12% | 17.82% |
| Validation | YOLOv10n | 42.57% | 31.84% | 31.07% | 17.35% |
| Test-dev | YOLO26n | 39.56% | 30.52% | 27.38% | 15.15% |
| Test-dev | YOLOv10n | 37.42% | 29.69% | 26.28% | 14.66% |

YOLO26n scored higher on all four overall metrics on both splits. The difference in mAP50–95 was about half a percentage point on each split, so the advantage was consistent but small. The model ranking also varied by class. On test-dev, for example, YOLOv10n achieved 33.7% AP50–95 for buses, compared with 33.2% for YOLO26n. [Validation comparison](results/val_model_comparison_640.csv) · [Test-dev comparison](results/test_dev_comparison.csv) · [Per-class results](results/test_dev_per_class.csv)

### Model Size and Speed

| Measure | YOLO26n | YOLOv10n |
| --- | ---: | ---: |
| Parameters reported at the start of training | 2.51 million | 2.71 million |
| Saved `best.pt` file size | 5.44 MB | 5.80 MB |
| Logged training and validation time | 2.47 h | 2.46 h |
| Test-dev inference time per image | 2.8 ms | 2.7 ms |

YOLO26n had fewer parameters at the start of training and produced a smaller checkpoint. Both runs took about the same time to train. YOLOv10n was 0.1 ms per image faster in the batched test-dev evaluation on the Colab Tesla T4. That figure covers the inference stage only. Since I measured it in a single evaluation, I would be cautious about expecting the same speed difference in another run. [YOLO26n training log](results/E0_yolo26n_640/results.csv) · [YOLOv10n training log](results/E2_yolov10n_640/results.csv) · [Test-dev timings](results/test_dev_runtime.csv)

### Conclusion

At 640 pixels, I would choose YOLO26n for this dataset because it scored slightly higher on both splits and had a smaller saved checkpoint. Across my experiments, increasing the resolution from 640 to 960 had a larger effect on detection accuracy than changing the YOLO version at 640. That was the more useful improvement for my final model.

## Optional – Test-Challenge


I compared the `best.pt` checkpoints from all four runs on the same 548 VisDrone validation images. I used validation mAP50–95 to choose the final model for the test-challenge.

| Experiment | Model | Input size | Validation mAP50–95 |
| --- | --- | ---: | ---: |
| E0 | YOLO26n baseline | 640 | 17.82% |
| **E1** | **YOLO26n with `scale=0.50`** | **960** | **24.95%** |
| E2 | YOLOv10n | 640 | 17.35% |
| E3 | YOLO26n with `scale=0.25` | 960 | 24.72% |

E3 close to E1, with a gap of 0.23 percentage points. E1 still had the highest validation mAP50–95, so I kept its `best.pt` checkpoint for the test-challenge predictions. The small gap means this choice reflects the results of these runs.

## Conclusion and Limitations

Increasing the input size gave me the clearest improvement. YOLO26n at 960 pixels achieved 24.95% validation mAP50–95 and 20.26% on test-dev, compared with 17.82% and 15.15% at 640 pixels. At the same 640-pixel input size, YOLO26n scored slightly higher than YOLOv10n on both splits. The follow-up experiment at 960 pixels showed that reducing `scale` to `0.25` gave a small increase in validation precision, while mAP50–95 was slightly lower on both splits.

I chose YOLO26n at 960 pixels with `scale=0.50` for the test-challenge because it had the highest validation mAP50–95. The test-dev results also showed a gain in recall, from 30.52% to 37.32%. The larger input took about 1.3 more hours to train, and inference time increased from 2.8 to 4.9 ms per image in my batched Colab T4 evaluation. I considered that extra cost worthwhile because the improvement appeared on both splits.
