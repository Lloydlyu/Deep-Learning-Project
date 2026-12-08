# PCB Defect Crop Classification with CNNs

**Jiarun Lyu · CMPE 401: Deep Learning for Engineers · University of British Columbia, Okanagan**

Given an annotated region of an inspected printed circuit board (PCB), can a small convolutional neural network distinguish six common defect types? In this individual project, I built a DeepPCB crop-classification pipeline and compared 11 CNN configurations. I used validation accuracy to select E10, a four-convolutional-layer CNN, then retrained it and evaluated its final weights on the official DeepPCB test split.

| E10 result | Accuracy | Macro-F1 | Correct / total |
| --- | ---: | ---: | ---: |
| Validation at epoch 10 | 97.20% | 97.22% | 1,321 / 1,359 |
| Held-out test | **96.05%** | **96.20%** | **3,016 / 3,140** |

E10 improved validation accuracy by **7.73 percentage points** over E0, the two-convolutional-layer baseline. The input is one annotated defect crop, and the output is one class label. The evaluation therefore measures classification given a known defect location.

## Dataset and preprocessing

DeepPCB contains 1,500 pairs of aligned reference and inspected image tiles. I used the inspected tiles and their bounding-box annotations. I shuffled the 1,000 official training tiles with Python seed `42`, assigned 800 to training and 200 to validation, and retained all 500 official test tiles. Splitting before cropping keeps all crops from a source tile in one partition. [DeepPCB dataset and documentation](https://github.com/tangsanli5201/DeepPCB)

| Partition | Source tiles | Defect crops |
| --- | ---: | ---: |
| Training | 800 | 5,514 |
| Validation | 200 | 1,359 |
| Test | 500 | 3,140 |
| **Total** | **1,500** | **10,013** |

I expanded each box by 16 pixels on all sides, clipped it to the tile boundaries, and saved the RGB crop as a PNG. The data loader resizes crops to `128 × 128` with bilinear interpolation and converts them to tensors. The six `ImageFolder` classes, in model output order, are **Copper** (spurious copper), **Mousebite**, **Open**, **Pin-hole**, **Short**, and **Spur**. That order also determines the confusion-matrix axes.

## Notebook walkthrough and usage

Open the final `PCB Defect Classification.ipynb` in [Google Colab](https://colab.research.google.com/). Use the version with the four-layer `BasicCNN`, **Save Weights**, and **Test**. Select a GPU under **Runtime → Change runtime type** for training. The notebook also supports CPU and uses PyTorch, torchvision, scikit-learn, NumPy, pandas, Pillow, Matplotlib, seaborn, and OpenCV.

### Train and test E10 from scratch

1. **Download and inspect the dataset.** Run **Import Libraries and data** to clone DeepPCB to `/content/DeepPCB`, then run **Count Images** to set `pcb_data_path` to its `PCBData` directory. The image preview cells display aligned reference and inspected tiles for orientation.
2. **Read the split files and annotations.** **Train/Test Split** reads `trainval.txt` and `test.txt` into `train_samples` and `test_samples`. Each entry pairs the inspected image path with its annotation file. **Read and count Annotatation** defines the annotation ID-to-name mapping and counts defects by class. The visualization cells draw annotated boxes and preview a crop so readers can inspect the inputs to the classifier.
3. **Split the tiles and write the crops.** **Batch Cropping** uses seed `42` to divide the 1,000 training tiles into training and validation, and retains the 500 official test tiles. **3. Train/Validation/Test** calls `crop_dataset` for each partition. For each annotation, it expands the box by 16 pixels, clips it to the inspected tile, and writes a PNG under `/content/PCB_Classification/{train,validation,test}/<class>/`. Use a fresh runtime when changing split or crop settings so old PNGs cannot carry over.
4. **Build the datasets and data loaders.** **PyTorch Dataset and Load Data** uses `ImageFolder` to load the three crop folders and `transform` to resize each crop to `128 × 128` and convert it to a tensor. Check for 5,514 training, 1,359 validation, and 3,140 test crops, and confirm that the datasets share the same class mapping. The training loader shuffles samples. The validation and test loaders preserve their order. A batch of 32 images has shape `[32, 3, 128, 128]`.
5. **Define and train the CNN.** **Basic CNN Model Design** builds `BasicCNN`, moves it to CUDA or CPU, and checks that a batch produces six logits per image. E10 has 228,966 trainable parameters. In **5. Basic CNN**, the training loop uses cross-entropy and Adam (`lr=0.001`) to update the weights for 10 epochs with batch size `32`. At the end of each epoch, the validation loop switches to `model.eval()` and computes loss and accuracy without updating the weights. The two loops record per-epoch loss and accuracy for **Learning Curves**. Recreate both the model and optimizer before starting a fresh training run.
6. **Export the checkpoint and validation results.** **Save Weights** checks the model and training settings, evaluates the final E10 weights on the validation loader, and writes `E10_last_epoch.pth`, `epoch_results.csv`, `parameters.json`, and the validation summaries to `/content/E10_results/<timestamp>/`. Run the ZIP download cell to keep those outputs. Run **Save Weights** before the helper cell that reads `save_dir / "epoch_results.csv"`. The **Save total learning curve figure** section reads saved histories for the E0–E10 comparison and is optional for an E10-only run.
7. **Evaluate the official test split.** Run **Test** after training or restoring E10. It uses the current `model` and a test loader with `shuffle=False`. Each crop receives the class with the highest logit. `y_true` and `y_pred` store the ground-truth and predicted class indices in matching order. The cell computes accuracy, macro-F1, and a confusion matrix. Run the next two export cells to save `E10_test_metrics.csv`, `E10_test_per_class_metrics.csv`, and `E10_test_confusion_matrix.pdf`. In the matrix, rows are true classes and columns are predicted classes.

For the full validation sweep, follow [Reproduce the comparison](#reproduce-the-comparison) after preparing the datasets.

### Evaluate the archived E10 weights

To reuse the recorded model, extract `E10_last_epoch.pth` from the latest E10 validation archive and place it at `/content/E10_last_epoch.pth`. Run data preparation and **Basic CNN Model Design** to create the datasets and the four-layer `model`. Run the following cell before **Test**.

```python
checkpoint = torch.load(
    "/content/E10_last_epoch.pth", map_location="cpu", weights_only=True
)
if checkpoint["class_to_idx"] != test_dataset.class_to_idx:
    raise ValueError("Checkpoint and test class mappings differ.")
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.to(device)
```

The **Test** cell uses `test_model = model`, so it will evaluate the restored weights. A fresh training run follows the same protocol. The data split is seeded, while the training initialization and minibatch order can vary.

### Predict the class of a single crop

After training E10 or restoring its weights, reuse the notebook’s `transform` and class order. This example reads the first prepared test crop. To classify your own image, set `crop_path` to an image that already contains one cropped defect region.

```python
from PIL import Image

crop_path = test_dataset.samples[0][0]
model_device = next(model.parameters()).device

with Image.open(crop_path) as image:
    batch = transform(image.convert("RGB")).unsqueeze(0).to(model_device)

model.eval()
with torch.inference_mode():
    class_index = model(batch).argmax(dim=1).item()

print(test_dataset.classes[class_index])
```

## CNN design and E0–E10 experiments

E0 uses two convolutional layers with output widths of `16` and `32`. Each uses a `3 × 3` kernel with stride `1` and padding `1`, then ReLU and `2 × 2` max pooling with stride `2`. Adaptive average pooling produces a `4 × 4` feature map per channel. The baseline classification head is `512 → 64 → 6`, with ReLU after the hidden layer and six output logits.

E10 uses the same convolution and pooling settings with widths of `16`, `32`, `64`, and `128`. Starting from a `3 × 128 × 128` input, its four max-pooling operations produce spatial sizes of `64 × 64`, `32 × 32`, `16 × 16`, and `8 × 8`. Adaptive average pooling produces a `128 × 4 × 4` tensor for the `2048 → 64 → 6` head.

The table gives final-epoch validation accuracy. E0–E9 use the archived comparison runs. The E10 row uses the later retraining run that supplied the final test weights.

| Run | Change from E0 | Epochs | Parameters | Val. accuracy |
| --- | --- | ---: | ---: | ---: |
| E0 | Baseline | 10 | 38,310 | 89.48% |
| E1 | 3 convolutional layers, widths 16–32–64 | 10 | 89,574 | 95.44% |
| E2 | 2 convolutional layers, widths 32–64 | 10 | 85,382 | 91.02% |
| E3 | LeakyReLU, negative slope 0.01 | 10 | 38,310 | 88.74% |
| E4 | Learning rate 0.01 | 10 | 38,310 | 91.17% |
| E5 | Learning rate 0.0001 | 10 | 38,310 | 71.52% |
| E6 | Training and validation batch size 64 | 10 | 38,310 | 88.23% |
| E7 | Training and validation batch size 128 | 10 | 38,310 | 78.73% |
| E8 | Shorter training | 5 | 38,310 | 83.89% |
| E9 | Longer training | 20 | 38,310 | 92.35% |
| **E10** | **4 convolutional layers, widths 16–32–64–128** | **10** | **228,966** | **97.20%** |

### Reproduce the comparison

1. Start from E0 with Adam at `0.001`, batch size `32`, and `10` epochs. For each row, change the corresponding model, optimizer setup, loader, or `epochs` value. Set the first linear layer’s input to `16 × final_channels` for architecture changes. Apply E3’s LeakyReLU in both the convolutional stack and the hidden classifier layer.
2. Keep the data split and preprocessing fixed, and start each run with new weights and an optimizer attached to that model. To save the data for the combined plot, set `run` to the experiment just completed and run the following cell.

   ```python
   run = "E0"
   run_dir = Path("/content/results/validation") / run
   run_dir.mkdir(parents=True, exist_ok=True)
   pd.DataFrame({
       "epoch": range(1, len(train_losses) + 1),
       "train_loss": train_losses,
       "validation_loss": val_losses,
       "train_accuracy": train_accuracies,
       "validation_accuracy": val_accuracies,
   }).to_csv(run_dir / "epoch_results.csv", index=False)
   ```

3. Set `RESULTS = Path("/content/results/validation")` in **Save total learning curve figure**. Provide one history per experiment in folders `E0` through `E10`. Set `E10_HISTORY_CSV = None` if the `E10` folder already contains the latest history, or point it to `save_dir / "epoch_results.csv"` to use the latest E10 export. When the histories are already in Colab, start with the plotting cell after the upload prompt.

### What the comparisons show

- **Depth and model size.** E1 reached 95.44% validation accuracy at a similar parameter count to E2’s 91.02%. E10 gained another 1.77 percentage points over E1 and used 5.98 times as many parameters as E0. Added layers also added pooling stages, so these runs measure the combined architecture changes.
- **Training budget.** E9’s validation accuracy rose from 87.34% at epoch 10 to 92.35% at epoch 20 within the same run. E8 ended after five epochs. The final-epoch table includes those different budgets.
- **E10 learning curves.** Validation loss rose from `0.1237` to `0.1550` at epoch 8 while training loss fell. By epoch 10, validation loss had reached its run minimum of `0.1163` and training accuracy was `99.22%`. The later recovery makes the epoch-8 divergence a temporary fluctuation in this run.

## Held-out test and error analysis

I evaluated the final E10 weights on 3,140 test crops. Macro-F1 gives each of the six classes equal weight. E10 made 124 errors. Open had the lowest recall, and the most frequent mistakes were **Open → Mousebite (30)** and **Open → Short (17)**. Together they accounted for **37.90%** of test errors.

| Class | Precision | Recall | F1 | Test crops |
| --- | ---: | ---: | ---: | ---: |
| Copper | 97.05% | 99.14% | 98.08% | 464 |
| Mousebite | 92.54% | 97.44% | 94.93% | 586 |
| Open | 98.20% | 90.90% | 94.41% | 659 |
| Pin-hole | 97.47% | 98.30% | 97.88% | 470 |
| Short | 94.57% | 94.77% | 94.67% | 478 |
| Spur | 96.91% | 97.52% | 97.21% | 483 |
| **Macro average** | **96.12%** | **96.34%** | **96.20%** | **3,140** |

## Project files

| File or folder | Contents |
| --- | --- |
| `PCB Defect Classification.ipynb` | Final Colab source for data preparation, CNN training, evaluation, and exports |
| [E0](results/validation/E0/) · [E1](results/validation/E1/) · [E2](results/validation/E2/) · [E3](results/validation/E3/) · [E4](results/validation/E4/) · [E5](results/validation/E5/) · [E6](results/validation/E6/) · [E7](results/validation/E7/) · [E8](results/validation/E8/) · [E9](results/validation/E9/) · [E10](results/validation/E10/) | Per-run `parameters.json`, `epoch_results.csv`, validation summaries, and confusion matrices |
| [`E10_last_epoch.pth`](results/validation/E10/E10_last_epoch.pth) | Optional archived weights for the selected E10 run |
| [`results/test/`](results/test/) | Final E10 [test metrics CSV](results/test/E10_test_metrics.csv), [per-class metrics CSV](results/test/E10_test_per_class_metrics.csv), and [confusion matrix PDF](results/test/E10_test_confusion_matrix.pdf) |
| `results/figures/` | Combined learning curves and representative test errors traced to their source tiles |
| `report/CMPE401_IEEE_Report.pdf` | Full experimental protocol, analysis, and references |

The paths above describe how to arrange the notebook and exports in the repository. The crop dataset is generated from the upstream DeepPCB download. The Colab instructions provide a training path if the checkpoint is unavailable.

## Limitations and next steps

- **Training variability.** The comparison reports one run per configuration. I would repeat the runs with predefined seeds and report variability alongside the means.
- **Generalization to new boards.** Seven directory groups appeared across training, validation, and testing. I would verify board or design identifiers and hold out entire groups to measure performance on unseen boards.
- **Known defect locations.** The model uses ground-truth boxes to produce the crops. I would test sensitivity to shifted boxes, then pair the classifier with a locator and evaluate the complete inspection pipeline.

## References

- S. Tang, F. He, X. Huang, and J. Yang, “Online PCB Defect Detector on a New PCB Defect Dataset,” 2019. [arXiv:1902.06197](https://arxiv.org/abs/1902.06197)
- S.-J. Lee, “Few-Shot Adaptation of Foundation Vision Models for PCB Defect Inspection,” *Journal of Imaging*, 2025. [Publisher version](https://www.mdpi.com/2313-433X/11/11/415)
- Dr. Ling Bai’s CMPE 401 lectures on CNNs, optimization, model selection, and classification metrics informed the experiment design and evaluation.
