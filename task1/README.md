# Task 1: Topic Modelling of BBC News with LSA and LDA

| | |
|---|---|
| Report | [Task1_Report_Topic_Modelling_LSA_LDA_BBC_News.pdf](Task1_Report_Topic_Modelling_LSA_LDA_BBC_News.pdf) (7 pages) |
| Workflow | `Task1_LSA_LDA.knwf`, 20 nodes (18 native, 2 Python) |
| Data | `C:\knime-lab-data\task1\bbc-text.csv` (`python get_data.py bbc`) |
| Run time | under 1 minute on a CPU |
| Needs | KNIME Textprocessing + Python Integration (bundled Python). The Keras environment is **not** needed. |

## Idea

A large collection of texts is hard to read one by one. Topic modelling finds, **without any labels**, a few
hidden themes (topics) that explain which words appear together, and tells for each document how much of each
theme it contains. This task applies two classic models to the same corpus and compares them:

- **LSA** (Latent Semantic Analysis): a truncated SVD of the TF-IDF document-term matrix. Linear algebra:
  fast and deterministic, but topic weights can be negative.
- **LDA** (Latent Dirichlet Allocation): each document is a mixture of topics, each topic a distribution over
  words, fitted by Gibbs sampling (MALLET). Every output is a probability.

Topic quality is measured with the **NPMI coherence** of the top 10 words of each topic, and with the
known news categories, which the models never see.

## Data

BBC News: 2,225 articles from 2004 to 2005 in five categories (sport 511, business 510, politics 417,
tech 401, entertainment 386), 384 words per article on average.

## Workflow

| Nodes | What they do | Subtask |
|---|---|---|
| 1 | CSV Reader: reads `bbc-text.csv` (category, text) | a |
| 2 to 8 | Strings To Document, Punctuation Erasure, Number Filter, N Chars Filter (< 3 letters), Case Converter, Stop Word Filter, Snowball Stemmer | b |
| 9 to 11 | Bag of Words, document frequency, Row Filter keeping terms in 3 to 2,002 documents | b |
| 12 to 15 | TF, IDF, Math Formula `TF x IDF`, Document Vector: a 2,225 x 9,101 TF-IDF matrix | c |
| 16 | Topic Extractor (Parallel LDA): k = 10, alpha = 0.1, beta = 0.01, 1,000 iterations, seed 42 | e |
| 17, 18 | Document Data Extractor (adds the category), Column Filter | |
| 19 | Python Script: LSA (`TruncatedSVD`, k = 10), top words, NPMI, comparison of the two models | d, f |
| 20 | Python View: t-SNE maps, word clouds, LDA convergence, NPMI against k | g |

Python is used only where KNIME has no node: the SVD and the figures.

## Results (k = 10)

| Measure | LSA | LDA |
|---|---|---|
| Mean NPMI coherence (top 10 words) | 0.065 | **0.230** |
| Negative topic weights | 47 % | 0 |
| Mean dominant-topic share of a document | 0.27 | **0.72** |
| Category recovered from the dominant topic | 48.7 % | **89.8 %** |
| Run time | **0.3 s** | 27 s |

- LDA gives ten topics a reader names at once: UK politics, markets, football and rugby, athletics and tennis,
  world affairs, film and music, courts, mobile and digital media, internet and software, public services.
- The first LSA topic is a generic "any news" axis; the next ones are contrasts (sport and film against
  politics), and from topic 5 on LSA picks up single news stories instead of themes.

## Experiments (subtask h)

One change per run; every run executes all 20 nodes.

| Run | NPMI LSA | NPMI LDA |
|---|---|---|
| Main: k = 10, TF-IDF, stemming | 0.065 | 0.230 |
| k = 5 | 0.103 | 0.250 (the 5 topics are exactly the 5 categories) |
| k = 20 | -0.133 | 0.246 |
| k = 50 | -0.273 | 0.219 |
| TF instead of TF-IDF | 0.141 | 0.230 (LDA unchanged: it reads the documents) |
| No stemming (12,938 terms) | 0.162 | 0.264 |
| alpha 0.01 / 0.5, beta 0.001 / 0.1 | 0.065 | 0.241 to 0.253 |

LDA stays coherent from 5 to 50 topics, while LSA falls below chance from 20 topics on.
The Dirichlet priors change little, because MALLET re-estimates them during sampling.

## Conclusion

LDA is the better tool to describe and browse a corpus: its topics are readable and match the categories,
and it is 3.5 times more coherent. LSA is about 90 times faster and deterministic, so it stays useful to
compress documents into a few features for search or classification, where readable topics are not needed.

## Run it

Import `Task1_LSA_LDA.knwf` into KNIME and press *Execute all*. Results: outputs of nodes 16 and 19, figures
in the view of node 20. To repeat an experiment, change node 16 "No. of topics" (and `K_LSA` in node 19),
node 16 alpha / beta, or node 15 vector value; for "no stemming", connect node 7 directly to node 9.
Full set-up: [Criticalreadme.txt](../Criticalreadme.txt).
