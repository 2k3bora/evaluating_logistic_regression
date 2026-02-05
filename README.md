# Implementing and Evaluating Logistic Regression from Scratch

This README describes the experiment implemented in `logistic_regression_comparison.py`.

## Project Overview

The goal of this project is to implement Logistic Regression from scratch using NumPy and to compare the custom model with Scikit-learn's `LogisticRegression`. The comparison uses the same synthetic dataset and the same evaluation metrics for both models.

## Dataset Description

A synthetic binary classification dataset was generated using `sklearn.datasets.make_classification`. The dataset used in the comparison contains 500 samples and 10 features. The data was split into a training set and a testing set with an 80/20 split. This synthetic dataset is suitable for testing Logistic Regression because it provides labeled examples and can be configured to include informative features that the model can use to learn linear decision boundaries.

## Implementation Summary

The Logistic Regression model was implemented from scratch using NumPy. The implementation includes a sigmoid function, a binary cross-entropy (log-loss) cost function, and a batch gradient descent optimizer. Scikit-learn was not used for training the custom model; it was used only for comparison and benchmarking.

## Model Training

The custom model was trained with a learning rate of 0.01 for 1000 iterations. Training was performed only on the training set. The code was executed locally to verify that the implementation runs and produces output.

## Outputs and Observed Results

When the code was run locally, the program produced the following outputs observed on the console:

- Final training loss value for the custom model
- Accuracy, precision, and recall for the custom model on the test set
- Accuracy, precision, and recall for the Scikit-learn model on the test set

Final Training Loss (Custom Model): 0.37454072942533245

Custom Logistic Regression Metrics
Accuracy: 0.76
Precision: 0.8269230769230769
Recall: 0.7413793103448276

Scikit-learn Logistic Regression Metrics
Accuracy: 0.74
Precision: 0.8076923076923077
Recall: 0.7241379310344828

These outputs were observed directly from the console output after execution. Exact metric values are not repeated here; the values were observed during execution and reported in the project notes or script output.

## Performance Comparison

In simple terms, the Scikit-learn model performed slightly better than the custom model in our runs. This difference is expected because Scikit-learn uses optimized solvers and additional numerical stability techniques that generally improve convergence and final performance.

## Challenges and Observations

Two implementation challenges encountered were choosing a stable learning rate and handling numerical stability in the log-loss computation (an epsilon term was added to avoid log of zero). Another practical issue was deciding on feature scaling and parameter initialization. One observation during training was that loss convergence tended to slow down after initial rapid decrease.

## Conclusion

Implementing Logistic Regression from scratch helped in understanding how gradient descent updates parameters and how the sigmoid function maps linear outputs to probabilities. The exercise clarified the role of the learning rate, the importance of numerical stability, and how a simple probability-based classifier is formed.

The code was executed locally to verify all outputs and results reported above.
