<h1 align="center">CMSC 170: BIR Tax Collection</h1>

<p align="center"><em>by 2by2</em></p>

<h3 align="center">GitHub Page: <a href="https://nthslies.github.io/cmsc170-project-bir-tax-collection/">https://nthslies.github.io/cmsc170-project-bir-tax-collection/</a></h3>

CMSC 170 (Introduction to Artificial Intelligence) group project, UPLB. Group **2by2**, Lab Section **EF-6L**.

We use machine learning on the Philippine Bureau of Internal Revenue (BIR) regional tax collection data to:

1. **Predict** whether a region's tax collection goes **up or down** compared to previous years (Naive Bayes, KNN, Perceptron).
2. **Identify groups** of regions with similar collection behavior from 2020-2024 (K-Means).

All algorithms are implemented from scratch in Python.

> **Looking for the code?** Go to [`milestone03/`](milestone03/). All the `.py` files are there, and they are explained in [Code (Milestone 03)](#code-milestone-03) below.

## Milestones

| Milestone | Focus | Folder |
|---|---|---|
| **Milestone 01** (October 23, 2026) | Dataset selection: the BIR Tax Collection Data, with the project objectives. | [`milestone01/`](milestone01/) |
| **Milestone 02** | Initial choice of algorithms: Naive Bayes, KNN, Perceptron, K-Means, and why each was picked. | [`milestone02/`](milestone02/) |
| **Milestone 03** | Implementation of the algorithms, data preparation, and evaluation. | [`milestone03/`](milestone03/) |

## Dataset

| | |
|---|---|
| **Name** | BIR Tax Collection Data |
| **Source** | BetterGov.ph open data |
| **Link** | https://data.bettergov.ph/datasets/20 |
| **Mirror** | https://huggingface.co/datasets/bettergovph/bir-tax-collection |
| **Local copy** | [`milestone03/dataset.zip`](milestone03/dataset.zip) |

## Algorithms

| Algorithm | Type | Goal | File |
|---|---|---|---|
| Naive Bayes | Classification | Predict up/down collection | [`naivebayes.py`](milestone03/naivebayes.py) |
| K-Nearest Neighbors (KNN) | Classification | Predict up/down collection | [`knn.py`](milestone03/knn.py) |
| Perceptron | Classification | Predict up/down collection | [`perceptron.py`](milestone03/perceptron.py) |
| K-Means | Clustering | Group regions by collection behavior | [`kmeans.py`](milestone03/kmeans.py) |

`knn.py` also produces the KNN trend graph, and `kmeans.py` runs per region.

## Repository Structure

```
.
├── milestone01/                    # Dataset selection
├── milestone02/                    # Initial choice of algorithms
├── milestone03/                    # Implementation: all the Python code
│   ├── dataset.zip                 # raw dataset
│   ├── filereader.py               # data loading
│   ├── normalize.py                # data cleaning and normalization
│   ├── cleaned_data.csv            # preprocessed dataset used by the algorithms
│   ├── naivebayes.py               # Naive Bayes classifier
│   ├── knn.py                      # KNN classifier
│   ├── perceptron.py               # Perceptron classifier
│   ├── kmeans.py                   # K-Means clustering
│   ├── evaluation.py               # evaluation metrics and graphs
│   ├── classification_results.csv  # classification outputs
│   ├── perceptron_training.csv     # Perceptron training records
│   └── results/                    # generated outputs (graphs, clustering results)
├── assets/                         # Files used by the project web page
├── index.html                      # Project web page (GitHub Pages)
├── styles.css                      # Styles for the web page
├── .gitignore
└── README.md
```

## Code (Milestone 03)

Everything below is inside [`milestone03/`](milestone03/).

**Data**

| File | Description |
|---|---|
| `dataset.zip` | The raw BIR tax collection data, compressed. |
| `cleaned_data.csv` | The preprocessed dataset used as input by all algorithms. Includes one-hot encoded months. |

**Data preparation**

| File | Description |
|---|---|
| `filereader.py` | Reads the dataset and provides it to the other scripts. Shared by the algorithm files. |
| `normalize.py` | Cleans and normalizes the data, including the one-hot encoding of months. |

**Evaluation and outputs**

| File | Description |
|---|---|
| `evaluation.py` | Computes evaluation metrics for the classifiers and draws comparison graphs. |
| `classification_results.csv` | Results produced by the classification algorithms. |
| `perceptron_training.csv` | Training information recorded by the Perceptron. |
| `results/` | Generated outputs such as graphs and clustering results. |

### Workflow

```
dataset.zip
    │
    ▼
filereader.py ──► normalize.py ──► cleaned_data.csv
                                        │
              ┌──────────────┬──────────┼───────────┐
              ▼              ▼          ▼           ▼
        naivebayes.py     knn.py   perceptron.py  kmeans.py
              │              │          │           │
              └──────┬───────┴──────────┘           │
                     ▼                              ▼
        classification_results.csv           results/ (clusters)
                     │
                     ▼
               evaluation.py ──► results/ (metrics, graphs)
```

### Getting Started

**Requirements**

- Python 3
- numpy
- matplotlib

**Running**

```
git clone https://github.com/nthslies/cmsc170-project-bir-tax-collection.git
cd cmsc170-project-bir-tax-collection/milestone03
```

1. Run evaluation.py
2. Select dataset.zip in /milestone03/dataset.zip
3. Check tables and graphs in /milstone03/results


CSV files are listed in the repository's `.gitignore`, so newly generated CSVs are not committed. Run the scripts to regenerate them.

## Web Page

`index.html`, `styles.css` and the `assets/` folder make up the project's GitHub Pages site, which presents the milestones: https://nthslies.github.io/cmsc170-project-bir-tax-collection/

## Team

Group 2by2, CMSC 170 Lab Section EF-6L

- Abucay, Mark Leo
- Labramonte, Nathalie Faith
- Reyes, Thomas III
- Solmoro, Kriztian Mer

## Acknowledgments

Data from [BetterGov.ph](https://data.bettergov.ph/datasets/20), originally published by the Bureau of Internal Revenue.
