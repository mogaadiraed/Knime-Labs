# Task 2: Fashion-MNIST Image Classification with a CNN

| | |
|---|---|
| Report | [Task2_Report_CNN_Fashion_MNIST.pdf](Task2_Report_CNN_Fashion_MNIST.pdf) (6 pages) |
| Workflows | `Task2_FashionMNIST_CNN.knwf` (baseline, 16 nodes) and 7 variants in [`variants/`](variants) |
| Data | `C:\knime-lab-data\task2\fashion-mnist_train.csv` and `_test.csv` (`python get_data.py fashion`) |
| Run time | about 13 min for the baseline, 11 to 12 min per variant (CPU, 20 epochs) |
| Needs | KNIME Keras Integration + the `knime_dl_keras` conda environment, Python Integration |

## Idea

A classical classifier reads the 784 pixels of a 28 x 28 image as independent numbers and ignores that
neighbouring pixels form edges and shapes. A **convolutional neural network** slides small learned filters
over the image, so it detects the same pattern (an edge, a collar, a sole) wherever it appears.
This task builds a CNN from KNIME's Keras layer nodes, one layer per node, and teaches it to recognise
ten kinds of clothes.

## Data

Fashion-MNIST (Zalando): 70,000 greyscale images of 28 x 28 pixels, 7,000 per class
(T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).
Both CSV files are merged and split again, **stratified 60 / 20 / 20**: 42,000 training,
14,000 validation and 14,000 test images.

## Workflow

| Nodes | What they do | Subtask |
|---|---|---|
| 1 | CSV Reader: reads both CSV files of the folder (70,000 x 785) | a |
| 2 | Math Formula (Multi Column): pixel / 255, so the inputs lie in [0, 1] | a |
| 3 | Columns to Collection: `label` to a collection, the Learner makes it one-hot | b |
| 4, 5 | Table Partitioner x 2: stratified 60 % training, then 50 / 50 validation and test | b |
| 6 to 13 | Keras layers: Input 28x28x1, Conv 32 3x3 ReLU, MaxPool 2x2, Conv 64 3x3 ReLU, MaxPool 2x2, Flatten, Dense 128 ReLU, Dense 10 softmax (225,034 parameters) | c |
| 14 | Keras Network Learner: Adam 0.001, 20 epochs, batch 32, seed 42 | c |
| 15 | Keras Network Executor: 10 class probabilities for the test set | d |
| 16 | Python View: one sample per class, confusion matrix, misclassified images | d |

Note: KNIME's Max Pooling default stride is 1, so stride 2 is set by hand to halve the image.

## Results of the baseline

- **Test accuracy 90.0 %** on 14,000 unseen images.
- Trouser, Bag, Sandal, Sneaker and Ankle boot are above 95 %. **Shirt is the weakest class (74.6 %)**,
  confused with T-shirts, pullovers and coats: at 28 x 28 pixels they share the same outline.
  A shirt is never taken for a shoe.
- **Overfitting**: training accuracy climbs to 98.5 % while validation stops at 90 to 91 %; the validation loss
  is lowest at epoch 7 (0.256) and almost doubles by epoch 20 (0.497).

## Improvements (subtask e)

Each variant is a copy of the baseline with one change (at most 20 nodes), trained with the same data,
seed and 20 epochs. The model is chosen on validation accuracy, as the lab asks.

| Variant (file in `variants/`) | Nodes | Parameters | Best val. acc. | Test acc. |
|---|---|---|---|---|
| Baseline | 16 | 225,034 | 0.914 | 0.900 |
| Dropout 0.25 + 0.5 (`_dropout`) | 18 | 225,034 | 0.916 | 0.914 |
| Batch normalisation (`_batchnorm`) | 18 | 225,418 | 0.908 | 0.912 |
| Dropout + batch norm (`_dropout_bn`) | 20 | 225,418 | 0.918 | 0.905 |
| **Third convolution (`_deeper`)** | 17 | 261,962 | **0.921** | **0.915** |
| Filters 16 / 32 (`_filters_16_32`) | 16 | 108,618 | 0.911 | 0.909 |
| Filters 64 / 128 (`_filters_64_128`) | 16 | 485,514 | 0.915 | 0.907 |
| Kernel 5 x 5 (`_kernel_5x5`) | 16 | 184,586 | 0.912 | 0.908 |

- **Dropout** is the only change that removes the overfitting (+1.4 points on the test set).
- The **third convolution** is the best model: 92.1 % validation, 91.5 % test accuracy, with 16 % more
  parameters. Doubling the filters brings nothing: the network is limited by overfitting and by the
  ambiguous classes, not by its size.
- The KNIME Learner delivers the network of the last epoch, not the best one, so part of the ranking can change
  from one run to the next (differences below one point, single seed).

## Run it

Import `Task2_FashionMNIST_CNN.knwf` (or a variant) into KNIME and press *Execute all*. During training,
right-click node 14 > *Learning Monitor*. The test accuracy, confusion matrix and errors are in the view of
node 16. Full set-up: [Criticalreadme.txt](../Criticalreadme.txt).
