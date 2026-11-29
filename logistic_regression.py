import numpy as np
import warnings

"""
Origin: Kit Rady's CS 349 homework 2 implementation

Edits may have been made to adapt this logistic regression implementation to suit the needs of this project.
"""


def sigmoid(z):
    """
    Helper function to compute the logistic function (sigmoid) for you.
    You shouldn't need to edit this.

    See: https://en.wikipedia.org/wiki/Logistic_function
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "overflow encountered in exp")
        return 1 / (1 + np.exp(-z))


class LogisticRegression():
    def __init__(self, learning_rate=1e-1, max_iter=200):
        """
        A logistic regression classifier. This binary classifier learns a
        linear boundary that separates input space into two, such that points
        on one side of the line are one class and points on the other side are
        the other class.

        Args:
            max_iter (int): the algorithm stops after this many iterations if
                it has not converged.

            learning_rate (float): how large of a gradient step to take at each
                update.

        """
        self.max_iter = max_iter
        self.learning_rate = learning_rate

    def fit(self, X, y):
        """
        Fit the model to the data.

        Args:
            X (np.ndarray): a NxK array containing N examples each with K features.
            y (np.ndarray): a Nx1 array containing binary targets.
        Returns:
            n_iters: the number of iterations the model took to converge,
                or self.max_iter
        """
        X2 = self.add_intercept(X)
        self.weights = np.zeros((X2.shape[1], 1))
        n_iters = 0

        for iter_count in range(1, 1 + self.max_iter):
            stop = self.update_weights(X2, y)
            n_iters = iter_count
            if stop:
                break

        return n_iters

    def add_intercept(self, X):
        """
        Helper function to add a column of 1's to your features
        """
        return np.concatenate([np.ones([X.shape[0], 1]), X], axis=1)

    def update_weights(self, X, y):
        """
        Perform one iteration of gradient descent for LogisticRegression

        Args:
            X: the Nx(K+1) matrix of features, including an intercept
            y: the Nx1 array of targets

        Returns:
            stop: Boolean indicating whether the model has converged
            (Do not return the weights; update those in-place)
        """
        g_x = np.dot(X * (-1), self.weights)
        h_x = 1 / (1 + np.exp(g_x))
        grad = np.transpose((h_x - y) * X)
        avg = np.sum(grad, axis=1, keepdims=True) / grad.shape[1]
        new_weights = self.weights - (avg * self.learning_rate)

        is_converged = np.allclose(new_weights, self.weights, 0.0001)
        self.weights = new_weights
        return is_converged

    def predict(self, X):
        """
        Given features, a 2D numpy array, use the trained model to predict
        target classes. Call this after calling fit.

        Args:
            X (np.ndarray): 2D array containing real-valued inputs.
        Returns:
            predictions (np.ndarray): Output of trained model on features,
                with predictions as {0, 1} labels.
        """

        X = self.add_intercept(X)
        g_x = np.dot(X, self.weights)
        h_x = np.array(g_x)
        h_x[h_x > 0] = 1
        h_x[h_x <= 0] = 0
        return h_x
