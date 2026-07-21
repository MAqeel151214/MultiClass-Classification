# Softmax Regression Projects

This directory contains machine learning workflows demonstrating multi-class and non-linear classification using Logistic and Softmax Regression.

## Project Overview

The directory includes three main projects that apply these regression techniques to different datasets:
1. **Iris Species Classification**: Classifying iris flower species based on physical measurements (multi-class).
2. **MNIST Digit Classification**: Classifying handwritten digits using Principal Component Analysis (PCA) for dimensionality reduction (multi-class).
3. **Polynomial Logistic Regression**: Demonstrating how to handle non-linearly separable data using polynomial features on a synthetic "moons" dataset (binary classification).

## Files

- `Softmax_Regression.ipynb`: A Jupyter Notebook demonstrating the classification of the Iris dataset.
- `Softmax_on_MNIST.ipynb`: A Jupyter Notebook demonstrating the classification of the MNIST dataset using PCA.
- `polynomial_logistic_regression.ipynb`: A Jupyter Notebook illustrating logistic regression with polynomial features on the 'moons' dataset.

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

### 3. Polynomial Logistic Regression (`polynomial_logistic_regression.ipynb`)
1. **Data Generation**: Generating a synthetic, non-linearly separable 2-class dataset using `sklearn.datasets.make_moons`.
2. **Linear Baseline**: Training and cross-validating a standard (linear) Logistic Regression model and observing its limitations through decision boundary visualization.
3. **Polynomial Features**: Applying `PolynomialFeatures` (degree 3) to transform the input features into a higher-dimensional space.
4. **Non-linear Classification**: Training a new Logistic Regression model on the transformed data, achieving higher cross-validated accuracy.
5. **Visualization**: Using custom plotting functions to visualize the non-linear decision boundary learned by the model.

## Setup and Usage

To run the notebooks, you will need the following libraries installed:
- `numpy`
- `pandas`
- `scikit-learn`
- `seaborn`
- `matplotlib`
- `jupyter`
- `mlxtend` (required for `polynomial_logistic_regression.ipynb`)

You can install them via pip:

```bash
pip install numpy pandas scikit-learn seaborn matplotlib jupyter mlxtend
```

Then, start the Jupyter Notebook server:

```bash
jupyter notebook
```

Open the desired notebook and run the cells sequentially to see the models in action.
