=====================================================================================================
 KNIME AI LAB, PART 3: TASKS 1-3 - CRITICAL README (read before running anything)
 Author: Mogaadi Raed  (https://github.com/mogaadiraed)
=====================================================================================================

CREDITS / SOURCE OF THE TASKS
  The three tasks come from the lab sheet "Lab-AI (Part-3)" by Abdelbacet Mhamdi (GitHub: a-mhamdi),
  part of the course repository "jlai - An Introduction to Artificial Intelligence with Julia"
  (MIT License). It is the main source used to find and work on these tasks:
    Lab sheet : https://github.com/a-mhamdi/jlai/blob/main/Slides-Labs/Lab-AI%20(Part-3).pdf
    Repository: https://github.com/a-mhamdi/jlai
    Author    : https://github.com/a-mhamdi
  The KNIME workflows, results and reports in this repository are my own work on those tasks.

This repository holds ONLY the KNIME workflows and the task reports (PDF). The data and the Python
environment are NOT in git (too big, and they can be rebuilt). Follow sections 1 to 4 in order on a new PC.

  README.md, taskN/README.md                                 overview, and one page per task (GitHub)
  task1/Task1_LSA_LDA.knwf                                   Task 1  topic modelling, LSA + LDA (20 nodes)
  task1/Task1_Report_Topic_Modelling_LSA_LDA_BBC_News.pdf    Task 1  report
  task2/Task2_FashionMNIST_CNN.knwf                          Task 2  CNN on Fashion-MNIST (16 nodes)
  task2/variants/*.knwf                                      Task 2e the 7 improvement variants
  task2/Task2_Report_CNN_Fashion_MNIST.pdf                   Task 2  report
  task3/Task3_TransferLearning.knwf                          Task 3  MobileNetV2 transfer learning (19 nodes)
  task3/Task3_FromScratch.knwf                               Task 3g small CNN from scratch (18 nodes)
  task3/Task3_Report_Transfer_Learning_MobileNetV2_Flowers.pdf  Task 3  report
  get_data.py                                                downloads the 3 datasets (section 3)
  LICENSE                                                    MIT

The .knwf files are exported WITHOUT data (reset): every node must be executed once after import.


-----------------------------------------------------------------------------------------------------
 1. SOFTWARE
-----------------------------------------------------------------------------------------------------
 a) KNIME Analytics Platform 5.12.1 (Windows), https://www.knime.com/downloads
    Install these extensions (Menu > Install Extensions):
      - KNIME Textprocessing                                     (Task 1)
      - KNIME Python Integration                                 (Python Script / Python View nodes)
      - KNIME Deep Learning - Keras Integration                  (Tasks 2, 3)
      - KNIME Image Processing                                   (Task 3: Image Reader, Image Calculator)
      - KNIME Image Processing - Deep Learning Extension         (Task 3: images -> Keras tensors)
    The Python Script / Python View nodes use KNIME's BUNDLED Python (pandas, numpy, scikit-learn,
    matplotlib, pillow are already in it). Nothing to install for them.

 b) Miniforge (conda), only for the Keras nodes of Tasks 2 and 3:
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe
    Install "Just Me" into the default folder  C:\Users\<you>\miniforge3


-----------------------------------------------------------------------------------------------------
 2. PYTHON ENVIRONMENT "knime_dl_keras" (Tasks 2 and 3 only; Task 1 does not need it)
-----------------------------------------------------------------------------------------------------
 KNIME's Keras nodes need Python 3.6 + Keras 2.2.4 + TensorFlow 1.x. Conda-forge's keras 2.2.4 pulls
 TensorFlow 1.4 (too old), so that one is replaced by TensorFlow 1.15.0 (CPU) from pip.
 Open "Miniforge Prompt" (Start menu) and run, one line at a time (about 10 min, about 2 GB on disk):

   conda create -y -n knime_dl_keras -c conda-forge --override-channels python=3.6 py4j pandas=0.23 jedi=0.13 python-dateutil=2.7 cairo=1.14 pillow=5.3 matplotlib=3.0 "pyarrow>=5.0.0" pyarrow-hotfix ipython=7.1 nbformat=4.4 jpype1=0.6.3 keras=2.2.4 h5py=2.8 absl-py=1.4 numpy scipy pip

   conda remove -y -n knime_dl_keras --force tensorflow

   conda run -n knime_dl_keras python -m pip install --no-cache-dir tensorflow==1.15.0

   conda run -n knime_dl_keras python -c "import tensorflow as tf, keras; print('TF', tf.__version__, 'Keras', keras.__version__)"
     -> must print:  TF 1.15.0 Keras 2.2.4   (TensorFlow warnings above that line are normal)

   conda clean --all -y        (optional: deletes the ~1 GB package download cache)

 Use -n knime_dl_keras (a NAME), not -p <folder>: only named environments appear by name in KNIME.

 Then in KNIME, Menu > Preferences:
   KNIME > Conda                 : Conda installation directory = C:\Users\<you>\miniforge3   -> Apply
   KNIME > Python Deep Learning  : tick "Use special Deep Learning configuration"
                                   Library = Keras, environment type = Conda,
                                   Keras environment = knime_dl_keras                         -> Apply
                                   The page must report the Keras installation as OK.
                                   Do NOT press "New environment...".
   KNIME > Python                : leave on "Bundled".

 Task 3 node 7 downloads the MobileNetV2 ImageNet weights (9 MB) on its first execution, so it needs
 internet once. They are cached in C:\Users\<you>\.keras\models.


-----------------------------------------------------------------------------------------------------
 3. DATA (about 390 MB, not in git)
-----------------------------------------------------------------------------------------------------
 The workflows read the data from this FIXED folder (absolute paths inside the nodes):

   C:\knime-lab-data\task1\bbc-text.csv                       BBC News, 2,225 articles, 5 categories
   C:\knime-lab-data\task2\fashion-mnist_train.csv            Fashion-MNIST, 60,000 rows (label, pixel1..784)
   C:\knime-lab-data\task2\fashion-mnist_test.csv             Fashion-MNIST, 10,000 rows
   C:\knime-lab-data\task3\flower_photos\<5 classes>\*.jpg     TF Flowers, 3,670 photos
   C:\knime-lab-data\task3\images_224\                        written by Task 3 node 1 (224x224 copies)

 One command creates all of it (any Python 3.6+ with numpy, e.g. the environment of section 2):

   conda run -n knime_dl_keras python get_data.py                 (from this repository's folder)
   ... or only some:  python get_data.py bbc fashion flowers

 What get_data.py does (to do it by hand):
   Task 1  http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip  (Greene & Cunningham, ICML 2006)
           one .txt per article in bbc/<category>/ -> CSV with columns category,text (one row per
           article, line breaks replaced by spaces, UTF-8).
   Task 2  https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/  (MIT licence)
           train-images-idx3-ubyte.gz, train-labels-idx1-ubyte.gz, t10k-images-idx3-ubyte.gz,
           t10k-labels-idx1-ubyte.gz -> CSVs "label,pixel1,...,pixel784" (same layout as the Kaggle
           "fashionmnist" CSVs, which can be used instead: same file names).
   Task 3  https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
           (CC-BY 2.0) -> extract so that C:\knime-lab-data\task3\flower_photos\daisy\... exists.
 Task 2's CSV Reader reads EVERY .csv in C:\knime-lab-data\task2: keep only the two files there.

 Data in another folder? Re-point node 1 after import: Task 1 and 2 = CSV Reader dialog (file/folder);
 Task 3 (both workflows) = the DATA and OUT lines at the top of the node 1 Python script.


-----------------------------------------------------------------------------------------------------
 4. RUNNING A TASK
-----------------------------------------------------------------------------------------------------
 1. Drag the .knwf onto the Local space in KNIME (or Local space > ... > Import workflow).
 2. Open it and press Execute all (Shift + F7).
 3. During training: right-click the Keras Network Learner > Learning Monitor.

 Measured on a CPU-only laptop (no GPU), without KNIME start-up:

   Workflow                   Time        Most of the time is in            Results
   Task 1                     < 1 min     node 16 LDA (about 25 s)          nodes 16, 19 outputs; node 20 view
   Task 2                     ~ 13 min    node 14 Learner (20 epochs)       node 14 monitor; node 16 view
   Task 2 variant (each)      11-12 min   the Learner                       same nodes (all 7: ~1 h 20 min)
   Task 3                     ~ 25 min    node 13 phase 1 (~16 min),        node 13/15 monitor; node 19 Scorer
                                          node 15 phase 2 (~6 min)
   Task 3 from scratch        ~ 14 min    the Learner (12 epochs)           node 18 Scorer

 Task 3 needs a lot of RAM (KNIME + TensorFlow): close other heavy programs while it trains.

 Experiments (change one setting and re-execute; KNIME re-runs only the changed node and what follows):
   Task 1  node 16 "No. of topics" + K_LSA in node 19 (5/20/50); node 16 alpha/beta; node 15 vector
           value TF instead of TF-IDF; no stemming = connect node 7 directly to node 9.
   Task 2  import a variant from task2/variants.
   Task 3  node 15 learning rate 1e-4 or 1e-3 (main 1e-5); node 14 START = 'block_13_expand' (more)
           or 'Conv_1' (fewer) (main 'block_16_expand'); frozen model only = connect node 13's network
           output to node 16 instead of node 15.


-----------------------------------------------------------------------------------------------------
 5. STORAGE: WHAT TAKES SPACE AND HOW TO FREE IT
-----------------------------------------------------------------------------------------------------
   This repository                     about 6 MB (workflows < 1 MB, the 3 report PDFs about 5.3 MB)
   C:\knime-lab-data                   about 390 MB; images_224 adds about 100 MB on each Task 3 run.
                                       Delete it when done: get_data.py rebuilds it.
   knime_dl_keras environment          about 2 GB.  Remove: conda env remove -n knime_dl_keras
   conda package cache                 conda clean --all -y
   Executed workflows in the KNIME     trained networks + tables, hundreds of MB per Task 2/3 workflow.
   workspace                           Free: right-click the workflow > Reset, then save; or delete it.
   Export to share                     right-click > Export, with "reset workflow before export" ticked
                                       (that is how the .knwf files here were made: < 100 KB each).


-----------------------------------------------------------------------------------------------------
 6. TROUBLESHOOTING
-----------------------------------------------------------------------------------------------------
 - knime_dl_keras not in the Keras environment list: set and APPLY the Conda directory first, reopen
   Preferences; check "conda env list" shows a line starting with "knime_dl_keras".
 - "Keras installation test timed out" (first start can take > 25 s): add this as the LAST line of
   knime.ini (in the KNIME install folder) and restart KNIME:
     -Dknime.dl.installationtesttimeout=300000
 - Node 1 fails with "file not found": the data is not in C:\knime-lab-data (section 3).
 - Task 3 Learner stops with a memory error: close other programs; in knime.ini lower -Xmx (for
   example -Xmx6g) so TensorFlow keeps enough RAM.
