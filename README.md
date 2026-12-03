# KNIME Labs: Artificial Intelligence, Part 3 (Tasks 1 to 3)

Three machine-learning tasks, each built as a KNIME 5.12.1 workflow and described in a short report (PDF).
Every task has its own page:

| Task | Topic | Workflow | Main result | Page |
|---|---|---|---|---|
| 1 | Topic modelling of BBC News with **LSA and LDA** | 20 nodes | LDA finds the 5 news categories (89.8 % purity, NPMI 0.230); LSA only 48.7 %, NPMI 0.065 | [task1](task1/README.md) |
| 2 | **CNN** image classification of Fashion-MNIST | 16 nodes + 7 variants | 90.0 % test accuracy; best variant (third convolution) 91.5 % | [task2](task2/README.md) |
| 3 | **Transfer learning** with MobileNetV2 on TF Flowers | 19 nodes + from-scratch copy | 79.5 % test accuracy after fine-tuning; a CNN from scratch gets 52.8 % | [task3](task3/README.md) |

## Source of the tasks

The three tasks come from the lab sheet **"Lab-AI (Part-3)"** by Abdelbacet Mhamdi
([a-mhamdi](https://github.com/a-mhamdi)), part of the course repository
[jlai: An Introduction to Artificial Intelligence with Julia](https://github.com/a-mhamdi/jlai) (MIT License).
It is the main source I used to find and work on these tasks:
[Slides-Labs/Lab-AI (Part-3).pdf](https://github.com/a-mhamdi/jlai/blob/main/Slides-Labs/Lab-AI%20(Part-3).pdf).
The KNIME workflows, results and reports in this repository are my own work on those tasks.

## Running the workflows

The data (about 390 MB) and the Python environment of the Keras nodes are **not** in the repository.
[Criticalreadme.txt](Criticalreadme.txt) explains every step; in short:

1. Install KNIME Analytics Platform 5.12.1 with the Textprocessing, Python Integration, Keras Integration,
   Image Processing and Image Processing Deep Learning extensions.
2. Tasks 2 and 3 only: create the conda environment `knime_dl_keras` (Python 3.6, Keras 2.2.4,
   TensorFlow 1.15) and select it in *Preferences > KNIME > Python Deep Learning*.
3. Download the data: `python get_data.py` writes the three datasets to `C:\knime-lab-data`.
4. Drag a `.knwf` file into KNIME and press *Execute all*.

## Repository layout

```
Criticalreadme.txt       set-up: software, Python environment, data, running, storage, troubleshooting
get_data.py              downloads the three datasets to C:\knime-lab-data
task1/                   LSA + LDA workflow, report, README
task2/                   CNN workflow, report, README; variants/ = the 7 improvement workflows
task3/                   transfer-learning workflow, from-scratch workflow, report, README
```

## Author and licence

Mogaadi Raed ([mogaadiraed](https://github.com/mogaadiraed)), Department of Electrical Engineering,
Institute of Technological Studies of Bizerte (ISET Bizerte).
Released under the MIT License ([LICENSE](LICENSE)). The datasets are not included and keep their own terms:
BBC News (Greene and Cunningham, ICML 2006), Fashion-MNIST (Zalando, MIT), TF Flowers (CC-BY 2.0).
