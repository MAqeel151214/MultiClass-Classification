# Softmax Regression Projects

This directory contains machine learning workflows demonstrating multi-class classification using Softmax Regression (Multinomial Logistic Regression).

## Project Overview

The directory includes two main projects that apply Softmax Regression to different datasets:
1. **Iris Species Classification**: Classifying iris flower species based on physical measurements.
2. **MNIST Digit Classification**: Classifying handwritten digits using Principal Component Analysis (PCA) for dimensionality reduction.

## Files

- `Softmax_Regression.ipynb`: A Jupyter Notebook demonstrating the classification of the Iris dataset.
- `Softmax_on_MNIST.ipynb`: A Jupyter Notebook demonstrating the classification of the MNIST dataset using PCA.

## Notebook Workflows

### 1. Iris Classification (`Softmax_Regression.ipynb`)
1. **Data Loading**: Loading the built-in Iris dataset using the Seaborn library.
2. **Data Preprocessing**: Encoding categorical 'species' labels into numerical values.
3. **Training and Test Sets**: Splitting data to teach the model and evaluate its performance on unseen data.
4. **Model Development**: Implementing the Multinomial Logistic Regression to handle the multi-class classification task.
5. **Model Evaluation**: Predicting species for the test set and reviewing accuracy along with the confusion matrix.
6. **Visualization**: Visualizing decision boundaries, feature relationships (pair plots), and a heatmap for the confusion matrix.

### 2. MNIST Classification with PCA (`Softmax_on_MNIST.ipynb`)
1. **Data Loading**: Loading the MNIST dataset.
2. **Data Preprocessing**: Separating features from labels and standardizing the data.
3. **Dimensionality Reduction (PCA)**: Applying Principal Component Analysis and analyzing the explained variance to select the optimal number of components.
4. **Model Development**: 
   - Training Logistic Regression using the top 2 PCA components.
   - Training Softmax Regression using the top 3 PCA components.
5. **Visualization**: Visualizing the data distribution using the top 2 PCA components.

## Setup and Usage

To run the notebooks, you will need the following libraries installed:
- `numpy`
- `pandas`
- `scikit-learn`
- `seaborn`
- `matplotlib`
- `jupyter`

You can install them via pip:

```bash
pip install numpy pandas scikit-learn seaborn matplotlib jupyter
```

Then, start the Jupyter Notebook server:

```bash
jupyter notebook
```

Open the desired notebook (`Softmax_Regression.ipynb` or `Softmax_on_MNIST.ipynb`) and run the cells sequentially to see the models in action.
