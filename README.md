# Movie Review Classifier

## Overview

In this project, I implement a binary sentiment classifier for movie reviews using a linear model built from scratch. The goal is to understand how different feature representations and optimization strategies affect model performance.

---

## Objective

The main objective of this project is to explore how text representation and training methods influence the effectiveness of a sentiment classification model. In particular, I compare Bag-of-Words and TF-IDF representations, and evaluate different optimization techniques such as Gradient Descent, Stochastic Gradient Descent (SGD), and SGD with Momentum.

---

## Approach

I designed a full pipeline for sentiment classification that includes:

- Data preprocessing and train/test splitting  
- Feature extraction using:
  - Bag-of-Words (BoW)  
  - TF-IDF  
- Implementation of a linear classifier using hinge loss  
- Training using different optimization strategies:
  - Gradient Descent  
  - Stochastic Gradient Descent (SGD)  
  - SGD with Momentum  

The model, loss function, and optimization procedures are implemented manually to better understand the underlying mechanics.

---

## Results

The results show that both feature representation and optimization method have a clear impact on performance:

| Method | Accuracy |
|--------|--------|
| BoW + GD | 81.8% |
| BoW + SGD | 84.5% |
| BoW + Momentum | 85.0% |
| TF-IDF + GD | 83.5% |
| TF-IDF + SGD | 89.5% |
| TF-IDF + Momentum | 86.5% |

The best performance is achieved using TF-IDF combined with SGD.

To evaluate generalization, I also compared test accuracy (86.5%) with cross-validation accuracy (83.8%), which indicates that the model generalizes reasonably well.

---

## Key Observations

From this analysis, I observed that:

- TF-IDF provides a more informative representation than Bag-of-Words  
- SGD improves both convergence speed and final performance compared to standard Gradient Descent  
- The choice of optimization method can be as important as the choice of feature representation  

---

## Repository Structure

The repository contains:

- `notebook.ipynb` — full implementation of the pipeline, including preprocessing, feature extraction, model training, and evaluation  
- `presentation/` — slides summarizing the methodology and results  

---

## How to Run

To run the project:
1. Clone the repository:

```bash
git clone https://github.com/Joel-Vazquez-Lopez/movie-review-classifier.git
```

2. Install required dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib
```

3. Open the notebook:

```bash
jupyter notebook notebook.ipynb
```

4. Run all cells to reproduce the results.
## Future Work

In future extensions of this project, I would consider:

- Applying transformer-based models such as BERT  
- Performing deeper error analysis  
- Evaluating performance on out-of-domain data  