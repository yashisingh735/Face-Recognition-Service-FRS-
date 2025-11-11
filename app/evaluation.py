import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

class FaceRecognitionEvaluator:
    def __init__(self):
        self.true_labels = []
        self.pred_labels = []
        self.scores = []

    def add_prediction(self, true_identity: str, pred_identity: str, confidence: float):
        """Add a prediction for evaluation"""
        self.true_labels.append(true_identity)
        self.pred_labels.append(pred_identity)
        self.scores.append(confidence)

    def calculate_metrics(self):
        """Calculate precision, recall, F1-score"""
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.true_labels, self.pred_labels, average='weighted'
        )
        accuracy = accuracy_score(self.true_labels, self.pred_labels)

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "accuracy": accuracy
        }

    def top_k_accuracy(self, k: int = 5):
        """Calculate top-K accuracy"""
        correct = sum(1 for true, pred in zip(self.true_labels, self.pred_labels) if true == pred)
        return correct / len(self.true_labels) if self.true_labels else 0

    def plot_confusion_matrix(self, save_path: str = None):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        labels = list(set(self.true_labels + self.pred_labels))
        cm = confusion_matrix(self.true_labels, self.pred_labels, labels=labels)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            plt.savefig(save_path)
        plt.show()

    def plot_score_distribution(self, save_path: str = None):
        """Plot distribution of confidence scores"""
        plt.figure(figsize=(10, 6))
        plt.hist(self.scores, bins=50, alpha=0.7)
        plt.title('Confidence Score Distribution')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')

        if save_path:
            plt.savefig(save_path)
        plt.show()

    def save_results(self, filepath: str):
        """Save evaluation results to JSON"""
        results = {
            "metrics": self.calculate_metrics(),
            "top_1_accuracy": self.top_k_accuracy(1),
            "top_5_accuracy": self.top_k_accuracy(5),
            "predictions": list(zip(self.true_labels, self.pred_labels, self.scores))
        }

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)