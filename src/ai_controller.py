"""From-scratch Multi-Layer Perceptron (MLP) neural network for street light control.

Implemented purely in Python (no external ML framework required) with:
- Z-score feature normalization fitted on training split only
- He weight initialization and ReLU hidden layers
- Softmax output layer with cross-entropy loss & L2 regularization
- Mini-batch Adam optimizer with early stopping on validation loss
- Detailed evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
- JSON export/import compatible with both Python inference and browser JavaScript
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .config import CLASS_NAMES, FEATURE_NAMES, MODELS_DIR, RESULTS_DIR
from .dataset import class_distribution, generate_synthetic_dataset, stratified_split


def _relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


class StandardScaler:
    """Zero-mean, unit-variance feature scaler."""

    def __init__(self, means: Sequence[float] | None = None, stds: Sequence[float] | None = None):
        self.means: List[float] = list(means) if means is not None else []
        self.stds: List[float] = list(stds) if stds is not None else []

    def fit(self, X: Sequence[Sequence[float]]) -> "StandardScaler":
        n = len(X)
        d = len(X[0])
        self.means = [sum(row[j] for row in X) / n for j in range(d)]
        self.stds = []
        for j in range(d):
            mu = self.means[j]
            var = sum((row[j] - mu) ** 2 for row in X) / n
            self.stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
        return self

    def transform_one(self, x: Sequence[float]) -> List[float]:
        return [(x[j] - self.means[j]) / self.stds[j] for j in range(len(x))]

    def transform(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        return [self.transform_one(row) for row in X]

    def to_dict(self) -> Dict[str, List[float]]:
        return {"means": self.means, "stds": self.stds}

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "StandardScaler":
        return cls(means=data["means"], stds=data["stds"])


class StreetLightMLP:
    """3-layer neural network (input -> hidden1 -> hidden2 -> num_classes)."""

    def __init__(
        self,
        layer_sizes: Sequence[int] = (9, 24, 16, 4),
        seed: int = 42,
        scaler: StandardScaler | None = None,
    ):
        self.layer_sizes = list(layer_sizes)
        self.scaler = scaler or StandardScaler()
        rng = random.Random(seed)

        self.weights: List[List[List[float]]] = []
        self.biases: List[List[float]] = []

        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # He normal initialization for ReLU networks
            std = math.sqrt(2.0 / fan_in)
            w = [[rng.gauss(0.0, std) for _ in range(fan_in)] for _ in range(fan_out)]
            b = [0.0 for _ in range(fan_out)]
            self.weights.append(w)
            self.biases.append(b)

    def _forward_raw(self, x: Sequence[float]) -> Tuple[List[List[float]], List[List[float]]]:
        """Forward pass returning (activations, pre_activations) for backprop."""
        activations: List[List[float]] = [list(x)]
        pre_activations: List[List[float]] = []

        current = list(x)
        num_layers = len(self.weights)
        for li in range(num_layers):
            w_layer = self.weights[li]
            b_layer = self.biases[li]
            z = [
                sum(w_row[j] * current[j] for j in range(len(current))) + b_layer[o]
                for o, w_row in enumerate(w_layer)
            ]
            pre_activations.append(z)
            if li < num_layers - 1:
                current = [_relu(v) for v in z]
            else:
                current = _softmax(z)
            activations.append(current)

        return activations, pre_activations

    def predict_proba_scaled(self, x_scaled: Sequence[float]) -> List[float]:
        activations, _ = self._forward_raw(x_scaled)
        return activations[-1]

    def predict_proba(self, x: Sequence[float]) -> List[float]:
        return self.predict_proba_scaled(self.scaler.transform_one(x))

    def predict(self, x: Sequence[float]) -> int:
        probs = self.predict_proba(x)
        return max(range(len(probs)), key=lambda i: probs[i])

    def predict_batch(self, X: Sequence[Sequence[float]]) -> List[int]:
        return [self.predict(row) for row in X]

    def _snapshot(self) -> Tuple[List[List[List[float]]], List[List[float]]]:
        return (
            [[list(row) for row in layer] for layer in self.weights],
            [list(b) for b in self.biases],
        )

    def _restore(self, snap: Tuple[List[List[List[float]]], List[List[float]]]) -> None:
        w_snap, b_snap = snap
        self.weights = [[list(row) for row in layer] for layer in w_snap]
        self.biases = [list(b) for b in b_snap]

    def compute_loss_and_accuracy(
        self,
        X_scaled: Sequence[Sequence[float]],
        y: Sequence[int],
        l2_reg: float = 0.0,
    ) -> Tuple[float, float]:
        n = len(X_scaled)
        total_loss = 0.0
        correct = 0
        for x, target in zip(X_scaled, y):
            probs = self.predict_proba_scaled(x)
            total_loss -= math.log(max(probs[target], 1e-12))
            if max(range(len(probs)), key=lambda i: probs[i]) == target:
                correct += 1
        data_loss = total_loss / n
        reg_loss = 0.0
        if l2_reg > 0.0:
            w_sq = sum(w * w for layer in self.weights for row in layer for w in row)
            reg_loss = 0.5 * l2_reg * w_sq / n
        return data_loss + reg_loss, correct / n

    def fit(
        self,
        X_train: Sequence[Sequence[float]],
        y_train: Sequence[int],
        X_val: Sequence[Sequence[float]],
        y_val: Sequence[int],
        epochs: int = 55,
        batch_size: int = 48,
        lr: float = 0.008,
        l2_reg: float = 1e-4,
        patience: int = 12,
        seed: int = 42,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Train the MLP using mini-batch Adam with early stopping."""
        rng = random.Random(seed)
        self.scaler.fit(X_train)
        Xs_train = self.scaler.transform(X_train)
        Xs_val = self.scaler.transform(X_val)

        # Initialize Adam moment buffers
        m_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        v_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        m_b = [[0.0 for _ in layer] for layer in self.biases]
        v_b = [[0.0 for _ in layer] for layer in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        best_val_loss = float("inf")
        best_epoch = 0
        best_snap = self._snapshot()
        epochs_without_improve = 0
        indices = list(range(len(Xs_train)))
        num_layers = len(self.weights)

        for epoch in range(1, epochs + 1):
            rng.shuffle(indices)
            # Cosine decay learning rate floor
            eff_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, epochs))))

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                bs = len(batch_idx)

                grad_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
                grad_b = [[0.0 for _ in layer] for layer in self.biases]

                for idx in batch_idx:
                    x = Xs_train[idx]
                    target = y_train[idx]
                    activations, pre_activations = self._forward_raw(x)

                    # Output gradient: dL/dz_out = probs - one_hot(target)
                    delta = list(activations[-1])
                    delta[target] -= 1.0

                    for li in range(num_layers - 1, -1, -1):
                        prev_act = activations[li]
                        for o in range(len(delta)):
                            d_o = delta[o]
                            grad_b[li][o] += d_o
                            gw_row = grad_w[li][o]
                            for j in range(len(prev_act)):
                                gw_row[j] += d_o * prev_act[j]

                        if li > 0:
                            z_prev = pre_activations[li - 1]
                            w_curr = self.weights[li]
                            next_delta = [0.0] * len(prev_act)
                            for j in range(len(prev_act)):
                                if z_prev[j] > 0.0:
                                    s = 0.0
                                    for o in range(len(delta)):
                                        s += w_curr[o][j] * delta[o]
                                    next_delta[j] = s
                            delta = next_delta

                # Adam parameter update
                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                inv_bs = 1.0 / bs

                for li in range(num_layers):
                    for o in range(len(self.weights[li])):
                        gb = grad_b[li][o] * inv_bs
                        m_b[li][o] = beta1 * m_b[li][o] + (1.0 - beta1) * gb
                        v_b[li][o] = beta2 * v_b[li][o] + (1.0 - beta2) * (gb * gb)
                        m_hat_b = m_b[li][o] / bc1
                        v_hat_b = v_b[li][o] / bc2
                        self.biases[li][o] -= eff_lr * m_hat_b / (math.sqrt(v_hat_b) + eps)

                        w_row = self.weights[li][o]
                        gw_row = grad_w[li][o]
                        mw_row = m_w[li][o]
                        vw_row = v_w[li][o]
                        for j in range(len(w_row)):
                            g = gw_row[j] * inv_bs + l2_reg * w_row[j]
                            mw_row[j] = beta1 * mw_row[j] + (1.0 - beta1) * g
                            vw_row[j] = beta2 * vw_row[j] + (1.0 - beta2) * (g * g)
                            m_hat = mw_row[j] / bc1
                            v_hat = vw_row[j] / bc2
                            w_row[j] -= eff_lr * m_hat / (math.sqrt(v_hat) + eps)

            tr_loss, tr_acc = self.compute_loss_and_accuracy(Xs_train, y_train, l2_reg=l2_reg)
            va_loss, va_acc = self.compute_loss_and_accuracy(Xs_val, y_val, l2_reg=l2_reg)
            history["train_loss"].append(round(tr_loss, 5))
            history["train_acc"].append(round(tr_acc, 5))
            history["val_loss"].append(round(va_loss, 5))
            history["val_acc"].append(round(va_acc, 5))

            if va_loss < best_val_loss - 1e-4:
                best_val_loss = va_loss
                best_epoch = epoch
                best_snap = self._snapshot()
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
                print(
                    f"  Epoch {epoch:02d}/{epochs} | "
                    f"train_loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
                    f"val_loss={va_loss:.4f} acc={va_acc*100:.2f}%"
                )

            if epochs_without_improve >= patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

        self._restore(best_snap)
        return history

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "architecture": self.layer_sizes,
            "feature_names": list(FEATURE_NAMES),
            "class_names": list(CLASS_NAMES),
            "scaler": self.scaler.to_dict(),
            "weights": [[[round(v, 7) for v in row] for row in layer] for layer in self.weights],
            "biases": [[round(v, 7) for v in b] for b in self.biases],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "StreetLightMLP":
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(
            layer_sizes=data["architecture"],
            scaler=StandardScaler.from_dict(data["scaler"]),
        )
        model.weights = data["weights"]
        model.biases = data["biases"]
        return model


def evaluate_predictions(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, object]:
    """Compute confusion matrix, accuracy, and per-class/macro P/R/F1."""
    k = len(CLASS_NAMES)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1

    total = len(y_true)
    accuracy = sum(cm[i][i] for i in range(k)) / max(1, total)

    per_class: Dict[str, Dict[str, float | int]] = {}
    precisions, recalls, f1s = [], [], []
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k) if r != i)
        fn = sum(cm[i][c] for c in range(k) if c != i)
        support = sum(cm[i])
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        per_class[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    # Baseline: always predict majority class
    majority_count = max(sum(cm[i]) for i in range(k))
    majority_baseline_acc = majority_count / max(1, total)

    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "majority_baseline_accuracy": round(majority_baseline_acc, 4),
        "macro_precision": round(sum(precisions) / k, 4),
        "macro_recall": round(sum(recalls) / k, 4),
        "macro_f1": round(sum(f1s) / k, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": list(CLASS_NAMES),
    }


def train_and_evaluate(
    num_samples: int = 6000,
    epochs: int = 55,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[StreetLightMLP, Dict[str, object]]:
    """End-to-end synthetic dataset creation, MLP training, evaluation, and export."""
    if verbose:
        print("[1/3] Generating synthetic multi-sensor dataset...")
    X, y = generate_synthetic_dataset(num_samples=num_samples, seed=seed)
    splits = stratified_split(X, y, train_ratio=0.60, val_ratio=0.20, seed=seed)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    if verbose:
        print(f"  Total={len(y)} | Train={len(y_train)} Val={len(y_val)} Test={len(y_test)}")
        print(f"  Class distribution: {class_distribution(y)}")
        print("[2/3] Training MLP (9 -> 24 -> 16 -> 4) with Adam optimizer...")

    model = StreetLightMLP(layer_sizes=(9, 24, 16, 4), seed=seed)
    history = model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=epochs,
        batch_size=48,
        lr=0.008,
        l2_reg=1e-4,
        patience=12,
        seed=seed,
        verbose=verbose,
    )

    if verbose:
        print("[3/3] Evaluating on held-out test set...")
    test_preds = model.predict_batch(X_test)
    eval_metrics = evaluate_predictions(y_test, test_preds)

    # Save artifacts
    model_path = MODELS_DIR / "model_weights.json"
    metrics_path = RESULTS_DIR / "metrics.json"
    model.save(model_path)

    full_metrics = {
        "model": "From-scratch MLP (9 -> 24 -> 16 -> 4, ReLU + Softmax, Adam)",
        "total_parameters": sum(
            len(row) for layer in model.weights for row in layer
        ) + sum(len(b) for b in model.biases),
        "dataset": {
            "total_samples": len(y),
            "train_samples": len(y_train),
            "val_samples": len(y_val),
            "test_samples": len(y_test),
            "class_distribution": class_distribution(y),
            "feature_names": list(FEATURE_NAMES),
        },
        "test_metrics": eval_metrics,
        "history": history,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"  Test Accuracy: {eval_metrics['accuracy']*100:.2f}% "
            f"(Macro F1: {eval_metrics['macro_f1']*100:.2f}%, "
            f"Baseline: {eval_metrics['majority_baseline_accuracy']*100:.2f}%)"
        )
        print(f"  Saved weights -> {model_path}")
        print(f"  Saved metrics -> {metrics_path}")

    return model, full_metrics
