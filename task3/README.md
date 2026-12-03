# Task 3: Transfer Learning with MobileNetV2 for Flower Classification

| | |
|---|---|
| Report | [Task3_Report_Transfer_Learning_MobileNetV2_Flowers.pdf](Task3_Report_Transfer_Learning_MobileNetV2_Flowers.pdf) (7 pages) |
| Workflows | `Task3_TransferLearning.knwf` (main, 19 nodes) and `Task3_FromScratch.knwf` (small CNN, 18 nodes) |
| Data | `C:\knime-lab-data\task3\flower_photos\` (`python get_data.py flowers`) |
| Run time | about 25 min for the main workflow, 14 min from scratch (CPU) |
| Needs | KNIME Keras Integration + `knime_dl_keras` environment, Image Processing + its Deep Learning extension, Python Integration; internet once for the MobileNetV2 weights (9 MB) |

## Idea

Training a deep image network from zero needs hundreds of thousands of labelled images. **Transfer learning**
re-uses a network already trained on ImageNet (1.2 million photos): its convolution layers (the backbone)
already detect edges, textures and object parts. We keep them, replace only the final classifier (the head)
by a small new one for our five classes, and train it on a few thousand photos:

1. **Phase 1**: backbone frozen, only the new head learns (Adam, learning rate 1e-3).
2. **Phase 2 (fine-tuning)**: the top block of the backbone is unfrozen and trained with a
   100 times smaller learning rate (1e-5), so the ImageNet features are adjusted, not destroyed.

MobileNetV2 needs about 0.3 billion multiply-adds per image (VGG16: 15.5 billion), so it is the practical
choice on a laptop CPU.

## Data

TF Flowers: 3,670 colour photos from the web in five classes (daisy 633, dandelion 898, roses 641,
sunflowers 699, tulips 799), resized to 224 x 224 and split **stratified 70 / 15 / 15**:
2,569 training, 550 validation and 551 test photos.

## Workflow

| Nodes | What they do | Subtask |
|---|---|---|
| 1 | Python Script: resizes the photos to 224 x 224 RGB, stratified 70 / 15 / 15 split, file list | a, b |
| 2 to 4 | Image Reader (Table), Image Calculator `Image / 127.5 - 1` (MobileNetV2 scaling), Columns to Collection | a |
| 5, 6 | Row Splitter x 2: test, training and validation sets | b |
| 7 | DL Python Network Creator: MobileNetV2, ImageNet weights, without its top | c |
| 8 | Keras Freeze Layers: freezes the 155 backbone layers (2,257,984 weights) | c |
| 9 to 12 | New head: Global Average Pooling, Dense 256 ReLU, Dropout 0.5, Dense 5 softmax (329,221 parameters) | c |
| 13 | Keras Network Learner, phase 1: Adam 1e-3, 12 epochs, batch 32 | d |
| 14 | DL Python Network Editor: unfreezes from `block_16_expand` to the end, except BatchNorm layers | d |
| 15 | Keras Network Learner, phase 2: Adam 1e-5, up to 12 epochs, early stopping (patience 3) | d |
| 16 to 19 | Keras Network Executor, Many to One (arg max), String Manipulation, Scorer (confusion matrix) | e, f |

`Task3_FromScratch.knwf` replaces the backbone, head and two phases by a small CNN
(Conv 32, Pool, Conv 64, Pool, Global Average Pooling, Dense 5; 19,717 weights) trained in one Learner.

## Results

| Run | Trainable parameters | Val. acc. | Test acc. |
|---|---|---|---|
| Frozen backbone, head only (phase 1) | 329,221 | 0.767 | 0.780 |
| **Fine-tuned from `block_16_expand`, lr 1e-5 (main)** | 1,208,261 | 0.788 | **0.795** |
| Fine-tuning lr 1e-4 | 1,208,261 | 0.750 | 0.766 |
| Fine-tuning lr 1e-3 | 1,208,261 | 0.637 | 0.630 |
| Unfreeze more (from `block_13_expand`) | 1,992,581 | 0.795 | 0.799 |
| Unfreeze fewer (only `Conv_1`) | 738,821 | 0.788 | 0.802 |
| Small CNN from scratch | 19,717 | 0.528 | 0.528 |

- The frozen backbone already reaches 77 % validation accuracy after **two epochs** (chance: 20 %).
- Fine-tuning at 1e-5 adds 1.5 points on the test set (78.0 to 79.5 %). A larger fine-tuning learning rate
  **destroys** the pre-trained features (63.0 % at 1e-3). The number of unfrozen layers matters little.
- Sunflowers (96 %) and daisies (93 %) are recognised best; **roses** are the weak class (46 % found),
  mostly taken for tulips.
- The CNN trained from scratch underfits at 52.8 %, 27 points below transfer learning:
  2,569 photos cannot teach the features MobileNetV2 learned from 1.2 million images.
- Accuracy is lower than MobileNetV2 usually reaches on this data, probably because of how Keras 2.2.4 handles
  frozen BatchNormalization layers, and because the KNIME Learner keeps the last epoch, not the best one.
  Other backbones and data augmentation were not run (many hours on a CPU).

## Run it

Import `Task3_TransferLearning.knwf` into KNIME and press *Execute all*; the test accuracy is in node 19.
For the frozen model, wire node 16 to node 13 instead of node 15 and re-execute nodes 16 to 19.
Experiments: node 15 learning rate, or `START` in node 14 (`block_13_expand` = more, `Conv_1` = fewer).
Task 3 needs a lot of RAM (KNIME + TensorFlow). Full set-up: [Criticalreadme.txt](../Criticalreadme.txt).
