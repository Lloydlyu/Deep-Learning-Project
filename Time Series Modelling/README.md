# Time Series Modelling with Deep Learning: Classification using Transformer and Forecasting using LSTM
## 1. Project Objective

In this project, I reproduced and benchmarked two time-series models from the official Keras examples. The first uses a Transformer to classify automotive engine sensor signals. The second uses a Long Short-Term Memory network (LSTM) to forecast temperature from historical weather observations. The Transformer assigns one class to a complete recording, while the LSTM predicts a future temperature from a window of past observations.

I reproduced the reference configurations, adapted the notebooks to run named experiments, and added code to save training histories, model checkpoints, and comparison tables. I used the validation and test metrics to explain the results and identify which changes improved performance under the experimental settings used in the project.

### 1.1 FordA Time-Series Classification with a Transformer

This classification task uses the FordA dataset which contains sensor signals recorded from an automotive subsystem. Each input is a sequence of **500 measurements from one sensor channel**. The model assigns the complete sequence to one of **two classes**. I used validation loss to select model weights and reported classification accuracy on the provided FordA test split.

The architecture experiments focused on the Transformer. The baseline used four Transformer blocks with four attention heads per block and applied global average pooling before the classification head. I tested how the number of blocks and heads, the input representation, and the way the sequence reached the classifier affected performance. The three main experiments examined the representation of time：

1. **Flattened readout.** I replaced global average pooling with `Flatten` so that the classification head received 500 time-indexed encoder outputs. Comparing this version with the original baseline tested whether retaining those outputs was more effective than averaging them across time.
2. **Patch embedding.** Starting from the flattened-readout design, I replaced the 500 individual inputs to the Transformer with 50 non-overlapping patches. A one-dimensional convolution mapped each group of 10 consecutive measurements to a 16-dimensional vector. This tested whether representing the signal as short waveform segments improved classification.
3. **Patch positional embeddings.** I added a trainable position vector to each patch before it entered the Transformer. Comparing this version with the patch model tested whether explicit position information improved performance within that patch configuration.
   

[Project notebook (GitHub)](notebooks/transformer_classification.ipynb) · [Keras tutorial](https://keras.io/examples/timeseries/timeseries_classification_transformer/) · [Official Keras notebook (Colab)](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_classification_transformer.ipynb)
### 1.2 Jena Climate Temperature Forecasting with an LSTM

The forecasting task uses historical observations from the Jena Climate dataset. Each input contains **120 hourly time steps with seven weather features**, and the model predicts **one future temperature value**. I followed the reference notebook's chronological training and validation setup and used the **lowest validation mean squared error (MSE)** on standardized temperature to compare runs.

The LSTM baseline used a single layer with 32 units and an Adam learning rate of 0.001. I tested six variants covering **hidden size, recurrent depth, learning rate, and output dropout**. I changed one LSTM setting at a time from the baseline and trained every configuration for up to 10 epochs and tested whether changing the number of layers or units, adjusting Adam’s learning rate, or adding output dropout lowered validation MSE.

[Project notebook (GitHub)](notebooks/timeseries_weather_forecasting.ipynb) · [Keras tutorial](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) · [Official Keras notebook (Colab)](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_weather_forecasting.ipynb)

### 1.3 Benchmark Outcomes

The benchmark contains **nine Transformer runs** and **seven LSTM runs**, including the two baselines. For FordA, the flattened-readout Transformer performed best, increasing test accuracy from **51.59% to 84.77%**. The two patch-based variants performed below the flattened-readout model in the configurations tested. For Jena Climate, lowering Adam’s learning rate to **0.0005** gave the lowest validation MSE, reducing it from **0.131655 to 0.111363** while retaining the baseline’s single-layer, 32-unit architecture.

## 2. Datasets and Models

### 2.1 FordA Engine-Signal Classification with a Transformer

The FordA dataset contains time-series measurements from an automotive engine subsystem. The task is to classify each complete sensor sequence into one of two classes based on its waveform.

| Item | Description |
|---|---|
| **Input** | One sensor channel with 500 consecutive measurements. Each example has shape `(500, 1)`. |
| **Target** | One class label for the entire sequence. The notebook maps the original label `-1` to `0` and keeps label `1`. |
| **Data split** | FordA provides 3,601 training examples and 1,320 test examples. The notebook shuffles the training examples with a fixed seed and reserves 20% of them for validation, leaving 2,880 examples for training and 721 for validation. |
| **Model output** | Two probabilities, one for each class, from a `Dense(2)` layer with softmax activation. The predicted class is the one with the higher probability. |

#### Baseline Transformer

The Keras baseline passes the input through **four Transformer encoder blocks**. Each block contains multi-head self-attention with **four attention heads**, a feed-forward section implemented with `Conv1D` layers, residual connections, layer normalization, and dropout.

After the encoders, `GlobalAveragePooling1D` averages across the 500 time steps. The resulting feature goes through a **128-unit ReLU layer**, followed by **40% dropout** and the two-class softmax output.

`Input (500, 1) → 4 Transformer encoder blocks → Global average pooling → Dense(128, ReLU) → Dropout → Dense(2, softmax)`

#### Training and Evaluation

The baseline is trained with **sparse categorical cross-entropy** and **Adam** at a learning rate of `0.0001`, using batches of 64 and a maximum of 150 epochs. Early stopping monitors validation loss and restores the weights from the epoch with the lowest validation loss. The primary reported metric is **test accuracy**, the proportion of correctly classified examples in the provided 1,320-example FordA test set.

[Original Keras example — Timeseries classification with a Transformer model](https://keras.io/examples/timeseries/timeseries_classification_transformer/)

### 2.2 Jena Climate Temperature Forecasting with an LSTM

The Jena Climate dataset contains historical weather observations recorded every 10 minutes at a weather station in Jena, Germany. The notebook samples one observation per hour within each input window and uses the resulting sequence to predict a future temperature.

| Item | Description |
|---|---|
| **Input** | A history window of 120 hourly time steps with seven weather features. Each example has shape `(120, 7)`. |
| **Features** | Pressure, temperature, saturation vapor pressure, vapor pressure deficit, specific humidity, air density, and wind speed. |
| **Target** | One future air-temperature value. The notebook uses a five-day history window and a nominal forecast offset of 12 hours. |
| **Data split** | The weather series is split chronologically at 71.5% before the training and validation windows are constructed. Feature means and standard deviations are calculated from the training portion and used to standardize the data. |
| **Model output** | A single numerical prediction on the standardized temperature scale. |

#### Baseline LSTM

The Keras baseline uses **one LSTM layer with 32 units**. The LSTM processes the 120 time steps in order and passes its final output vector to a **linear `Dense(1)` layer**, which produces the temperature prediction.

`Input (120, 7) → LSTM(32) → Dense(1) → Predicted standardized temperature`

#### Training and Evaluation

The baseline is trained with **mean squared error (MSE)** and **Adam** at a learning rate of `0.001`, using batches of 256 and a maximum of 10 epochs. The notebook monitors validation loss for early stopping and saves the weights whenever validation loss improves.

The primary reported metric is **best validation MSE**, the lowest `val_loss` recorded during training. It is the mean of the squared differences between the predicted and observed **standardized temperatures** on the validation set. Lower values indicate better forecasting performance under this evaluation setup.

[Original Keras example — Timeseries forecasting for weather prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/)


## 3. How to Reproduce

### 3.1 Open the Notebooks in Google Colab

| Task | GitHub notebook | Run in Colab |
|---|---|---|
| FordA classification with a Transformer | [View notebook](notebooks/transformer_classification.ipynb) | [Open in Colab](https://colab.research.google.com/github/Lloydlyu/Deep-Learning-Project/blob/main/notebooks/transformer_classification.ipynb) |
| Jena Climate forecasting with an LSTM | [View notebook](notebooks/timeseries_weather_forecasting.ipynb) | [Open in Colab](https://colab.research.google.com/github/Lloydlyu/Deep-Learning-Project/blob/main/notebooks/timeseries_weather_forecasting.ipynb) |

Open a notebook in Colab and select **File → Save a copy in Drive** to edit your own copy. To use a GPU, select **Runtime → Change runtime type** and choose an available GPU. Both notebooks download their datasets when the data-loading cells are run. Allow access to Google Drive when the notebook asks for it so that it can save the results.

Both project notebooks include a `baseline` setting that uses the original Keras model configuration. The official reference notebooks are linked in Section 2 and can also be run directly with **Runtime → Run all**. To reproduce the comparison tables in this project, follow the steps below and save each run before selecting the next experiment.

### 3.2 Reproduce the FordA Transformer Experiments

1. Run the Google Drive setup, dataset-loading, and model-definition cells at the top of the notebook.
2. In the first training cell, set `EXPERIMENT = "baseline"`. Run the cell to train the original Transformer configuration and evaluate it on the FordA test set.
3. Run the **Save results** cell at the bottom of the notebook. Repeat this step after each training run so that the correct model and metrics are saved together.
4. To reproduce the other configurations, use the training cells in the following order.

| Training cell | Experiment settings |
|---|---|
| First Transformer training cell | `baseline`, `fewer_blocks`, `fewer_heads`, `input_projection`, `combined` |
| Cell with the convolutional projection | `conv_projection` |
| Cell that replaces global average pooling with `Flatten` | `flatten_readout` |
| Cell with the temporal patch model | `patch_embedding`, `patch_position_embedding` |

For a cell with several settings, change `EXPERIMENT` and run the cell once for each setting. In a fresh Colab session, run the first training cell before the `flatten_readout` cell because the latter uses the experiment dictionary created earlier.

The notebook saves each run's model (`model.keras`), epoch history (`history.csv`), and metrics (`summary.csv`) in a separate folder under `MyDrive/CMPE401/Transformer/FordA_Results/`. The `comparison.csv` file in that directory summarizes the saved runs.

**Best Transformer configuration:** `flatten_readout`, which achieved **84.77% test accuracy**.

### 3.3 Reproduce the Jena Climate LSTM Experiments

1. Run the setup, dataset-loading, and preprocessing cells through **Validation dataset**. This creates `dataset_train` and `dataset_val`.
2. In the model-building cell under **Training**, set `EXPERIMENT = "baseline"`. Run the cell to build the original single-layer LSTM with 32 units.
3. Run the next cell, which starts with `path_checkpoint = "model_checkpoint.weights.h5"`. This cell trains the model and saves the weights from the epoch with the lowest validation loss.
4. Run the **Save results** cell at the bottom of the notebook. To reproduce another experiment, change `EXPERIMENT` in the model-building cell and repeat steps 2–4.

The reported comparison includes `baseline`, `larger_lstm`, `stacked_lstm`, `three_layer_lstm`, `lower_learning_rate`, `higher_learning_rate`, and `output_dropout`.

The notebook saves `history.csv`, `loss_curves.png`, `summary.csv`, and the best model weights for each experiment under `MyDrive/CMPE401/LSTM/Jena_Results/benchmark/`. The `comparison.csv` file is sorted by `best_val_mse`, with the lowest value at the top.

**Best LSTM configuration:** `lower_learning_rate`, a single-layer LSTM with 32 units and an Adam learning rate of `0.0005`. Its best validation MSE was **0.111363** on standardized temperature.

## 4. Experiments and Results

### 4.1 FordA Transformer Classification

I used the same FordA data split for all Transformer experiments. I selected the checkpoint with the lowest validation loss in each run and reported its accuracy on the FordA test set. The **Compared with** column shows the reference used to calculate the change in accuracy.

| Experiment | Change | Compared with | Best validation loss ↓ | Test accuracy ↑ | Change in test accuracy |
|---|---|---|---:|---:|---:|
| `baseline` | Original Transformer with global average pooling | — | 0.692669 | 51.59% | — |
| `flatten_readout` | Replace global average pooling with `Flatten` | `baseline` | **0.331753** | **84.77%** | **+33.18 percentage points** |
| `patch_embedding` | Use 50 non-overlapping patches of 10 samples each, with a 16-dimensional embedding per patch | `flatten_readout` | 0.691894 | 51.67% | −33.11 percentage points |
| `patch_position_embedding` | Add a learnable position vector to each patch | `patch_embedding` | 0.692223 | 48.64% | −3.03 percentage points |

The flattened readout gave the best result. It kept the encoder outputs in time order and gave the classification head 500 values instead of one average. The patch model changed how the waveform was represented before it entered the Transformer and performed worse than the flattened-readout model. Adding positional embeddings also did not improve the patch model in this experiment.

[Full Transformer comparison — all 9 runs](results/Transformer_comparison.csv)

### 4.2 Jena Climate LSTM Forecasting

I used the same chronological training and validation split and a maximum of 10 epochs for each LSTM configuration. The metric is the **lowest validation MSE** recorded during training, calculated on the standardized temperature scale. Each variant below changed one setting relative to the baseline.

| Experiment | Change | Compared with | Trainable parameters | Best validation MSE ↓ | Change in validation MSE |
|---|---|---|---:|---:|---:|
| `baseline` | One LSTM layer with 32 units and an Adam learning rate of `0.001` | — | 5,153 | 0.131655 | — |
| `lower_learning_rate` | Reduce the learning rate to `0.0005` | `baseline` | 5,153 | **0.111363** | **−0.020292** |
| `stacked_lstm` | Add a second 32-unit LSTM layer | `baseline` | 13,473 | 0.124157 | −0.007499 |
| `output_dropout` | Add 20% dropout after the LSTM layer | `baseline` | 5,153 | 0.124218 | −0.007437 |
| `larger_lstm` | Increase the hidden size from 32 to 64 units | `baseline` | 18,497 | 0.152264 | +0.020609 |

Reducing the learning rate gave the largest improvement, lowering the best validation MSE by **15.41%** with the same number of parameters. The two-layer model and the dropout model also improved on the baseline and performed similarly to each other. Increasing the hidden size to 64 units increased the validation error under the training settings used here.

[Full LSTM comparison — all 7 runs](results/LSTM_comparison.csv)


## 5. Key Findings

### 5.1 The Transformer performed best when the classifier received the full sequence




Replacing global average pooling with `Flatten` raised FordA test accuracy from **51.59% to 84.77%**, a gain of **33.18 percentage points**. The baseline averaged the encoder outputs across 500 time steps before classification. Averaging can hide differences in shape when two waveforms produce similar mean outputs. `Flatten` passed all 500 encoder outputs to the classification head in time order.

Reducing the number of Transformer blocks or attention heads did not change test accuracy. When I checked the predictions from `conv_projection`, I found that it assigned all 1,320 test samples to class `0`. It got 681 predictions right because that many samples were labeled `0`, which accounts for its 51.59% accuracy.

The patch models reached **51.67%** without positional embeddings and **48.64%** with them. At the patch size and training settings I tested, both scored below the model that passed the full sequence of encoder outputs to the classifier. `Flatten` also increased the input size of the dense classifier, so the accuracy gain reflects the readout change as a whole.

### 5.2 The LSTM improved most when I adjusted the learning rate


For the LSTM, lowering Adam's learning rate from **0.001 to 0.0005** reduced the best validation MSE from **0.131655 to 0.111363**, a drop of **15.41%**. Both runs used one LSTM layer with 32 units and had 5,153 trainable parameters.

Adding a second LSTM layer lowered the best validation MSE to **0.124157**. Adding 20% output dropout gave a similar result of **0.124218**. Increasing the hidden size to 64 units or using three LSTM layers produced higher validation errors than the baseline. Lowering the learning rate helped more than any of the changes to model size that I tested.

The best result for the lower-learning-rate model occurred at epoch 10, the final epoch of the run. This finding describes performance within the 10-epoch training budget.

## 6. Reflection

### 6.1 Which model did you find easier to understand and why?

I think the LSTM easier to understand. I could follow the workflow from the input to the prediction. The model reads a window of historical weather data, processes the observations in order, and uses the final LSTM output to predict one temperature value. The original model also has a simple structure, with one LSTM layer followed by a dense output layer. This made it easier for me to understand what changed when I added another LSTM layer or adjusted the learning rate.

The Transformer took me longer to understand. I had to trace how the signal passed through attention, residual connections, and the classification head. The most useful step was checking what the classifier actually received after pooling. Once I saw that global average pooling reduced the 500 time steps to one value in the baseline, I understood why changing the way the classifier reads the sequence was worth testing.

### 6.2 What improvement did you try, and what did you learn from it?

**FordA Transformer.** I tested changes to the number of encoder blocks and attention heads, the input projection, and the way the sequence was passed to the classifier. The most effective change was replacing global average pooling with `Flatten`, which increased test accuracy by **33.18 percentage points**. I also tried dividing the signal into patches and adding learnable positional embeddings. Neither patch variant reached the performance of the flattened-readout model in my experiments. This taught me to check what information reaches the classifier before changing the size of the Transformer. I also learned to inspect individual predictions. One variant achieved 51.59% accuracy by assigning every test sample to class `0`, which was the most common class.

**Jena Climate LSTM.** I compared different hidden sizes, numbers of layers, learning rates, and output dropout settings. The best change was reducing Adam’s learning rate from `0.001` to `0.0005`. This reduced the best validation MSE by **15.41%** with the same single-layer, 32-unit architecture. Adding a second layer or using 20% output dropout also helped, while the three-layer and 64-unit models performed worse than the baseline. I learned that increasing model size can add parameters without improving forecasting. In this case, a change to the training settings gave the best result within the 10-epoch budget.

Across both tasks, I learned to give each experiment a clear reference. For example, I compared positional embeddings with the same patch model without them, and I compared each LSTM variant with the original LSTM configuration. These comparisons helped me explain both the improvements and the changes that did not work.
#### Why most Transformer runs stayed near 50% accuracy

The FordA test set had 681 samples from class 0 and 639 from class 1. Predicting class 0 every time would give 51.59% accuracy, the same score as the Transformer baseline and several other runs. I checked the predictions from `conv_projection` and confirmed that it assigned all 1,320 test samples to class 0.

Each FordA sample has 500 time steps and one feature per step. The attention and feed-forward branches also return one feature per step. With a single feature, layer normalization subtracts that value from itself, leaving only a learned offset. The residual connections still carry the waveform through the encoder. Global average pooling then averages the output across all 500 steps. Since each waveform is standardized to have a mean close to zero, the classifier receives nearly the same pooled value for every sample. Changing the number of attention heads or Transformer blocks leaves this bottleneck in place.

Replacing global average pooling with `Flatten` gave the classifier all 500 encoder outputs in time order, so it could use the shape of the waveform. Test accuracy rose from 51.59% to 84.77%, a gain of 33.18 percentage points and the largest improvement I saw on FordA. `Flatten` also gave the dense classifier more inputs and trainable parameters, so the gain reflects the readout change as a whole.
