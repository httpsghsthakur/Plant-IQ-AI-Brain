"""
PlantIQ AI Brain - 4M+ Parameter Tabular Deep Residual Network & Autoencoder.

Provides scikit-learn-compatible Keras 3 / TensorFlow neural estimators with
>= 4,000,000 trainable parameters for every tabular & operational model,
using only local project-trained weights (no external/pretrained weights).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score

logger = logging.getLogger("plantiq.ml.tabular_resnet")

MIN_REQUIRED_PARAMS = 4_000_000


def _build_resnet_backbone(
    n_features: int,
    width: int = 1024,
    num_blocks: int = 4,
    dropout_rate: float = 0.15,
):
    """Build a Tabular ResNet backbone with >= 4M trainable parameters."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(n_features,), name="tabular_features")
    x = layers.Dense(width, kernel_initializer="he_normal", name="input_proj")(inputs)
    x = layers.LayerNormalization(name="input_ln")(x)
    x = layers.Activation("swish", name="input_swish")(x)

    for idx in range(num_blocks):
        shortcut = x
        h = layers.Dense(width, kernel_initializer="he_normal", name=f"block{idx}_fc1")(x)
        h = layers.LayerNormalization(name=f"block{idx}_ln1")(h)
        h = layers.Activation("swish", name=f"block{idx}_act1")(h)
        h = layers.Dropout(dropout_rate, name=f"block{idx}_drop")(h)
        h = layers.Dense(width, kernel_initializer="he_normal", name=f"block{idx}_fc2")(h)
        h = layers.LayerNormalization(name=f"block{idx}_ln2")(h)
        x = layers.Add(name=f"block{idx}_add")([shortcut, h])
        x = layers.Activation("swish", name=f"block{idx}_out")(x)

    x = layers.Dense(width // 2, kernel_initializer="he_normal", name="head_fc")(x)
    x = layers.LayerNormalization(name="head_ln")(x)
    x = layers.Activation("swish", name="head_swish")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="head_drop")(x)
    return inputs, x


class _BaseTabularResNet(BaseEstimator):
    """Base scikit-learn-compatible Keras Tabular ResNet with joblib serialization."""

    def __init__(
        self,
        width: int = 1024,
        num_blocks: int = 4,
        dropout_rate: float = 0.15,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 25,
        batch_size: int = 64,
        random_state: int = 42,
    ):
        self.width = width
        self.num_blocks = num_blocks
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.model_ = None
        self.n_features_in_: int = 0
        self.parameter_count_: int = 0
        self._serialized_weights: Optional[list] = None
        self._out_dim: int = 1

    def count_params(self) -> int:
        if self.model_ is not None:
            self.parameter_count_ = int(self.model_.count_params())
        return self.parameter_count_

    def _build_and_compile(self, n_features: int, out_dim: int):
        raise NotImplementedError

    def _ensure_model(self):
        if self.model_ is None and self._serialized_weights is not None and self.n_features_in_ > 0:
            self._build_and_compile(self.n_features_in_, self._out_dim)
            self.model_.set_weights(self._serialized_weights)
            self.parameter_count_ = int(self.model_.count_params())

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        if self.model_ is not None:
            state["_serialized_weights"] = self.model_.get_weights()
            state["parameter_count_"] = int(self.model_.count_params())
        state["model_"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]):
        self.__dict__.update(state)
        self.model_ = None


class TabularResNetRegressor(_BaseTabularResNet, RegressorMixin):
    """4M+ parameter Tabular ResNet for continuous regression targets."""

    def _build_and_compile(self, n_features: int, out_dim: int = 1):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.keras.utils.set_random_seed(self.random_state)
        inputs, head = _build_resnet_backbone(
            n_features=n_features,
            width=self.width,
            num_blocks=self.num_blocks,
            dropout_rate=self.dropout_rate,
        )
        outputs = layers.Dense(out_dim, activation="linear", name="reg_head")(head)
        model = keras.Model(inputs=inputs, outputs=outputs, name="plantiq_tabular_resnet_reg")
        optimizer = keras.optimizers.AdamW(
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        model.compile(optimizer=optimizer, loss="huber", metrics=["mae"])
        self.model_ = model
        self.n_features_in_ = n_features
        self._out_dim = out_dim
        self.parameter_count_ = int(model.count_params())

    def fit(self, X, y, **kwargs):
        from tensorflow import keras

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(np.mean(y_raw))
        y_std = float(np.std(y_raw))
        self.y_std_ = y_std if y_std > 1e-6 else 1.0
        y_arr = (y_raw - self.y_mean_) / self.y_std_

        self._build_and_compile(X_arr.shape[1], out_dim=1)

        val_split = 0.15 if len(X_arr) >= 20 else 0.0
        callbacks = []
        if val_split > 0:
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                )
            )

        self.model_.fit(
            X_arr,
            y_arr,
            epochs=self.epochs,
            batch_size=min(self.batch_size, max(8, len(X_arr))),
            validation_split=val_split,
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict(self, X):
        self._ensure_model()
        X_arr = np.asarray(X, dtype=np.float32)
        preds = self.model_.predict(X_arr, verbose=0).reshape(-1)
        return preds * getattr(self, "y_std_", 1.0) + getattr(self, "y_mean_", 0.0)

    def score(self, X, y, sample_weight=None):
        preds = self.predict(X)
        return float(r2_score(y, preds, sample_weight=sample_weight))


class TabularResNetClassifier(_BaseTabularResNet, ClassifierMixin):
    """4M+ parameter Tabular ResNet for binary and multi-class classification."""

    def _build_and_compile(self, n_features: int, out_dim: int):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.keras.utils.set_random_seed(self.random_state)
        inputs, head = _build_resnet_backbone(
            n_features=n_features,
            width=self.width,
            num_blocks=self.num_blocks,
            dropout_rate=self.dropout_rate,
        )
        outputs = layers.Dense(out_dim, activation="softmax", name="cls_head")(head)
        model = keras.Model(inputs=inputs, outputs=outputs, name="plantiq_tabular_resnet_cls")
        optimizer = keras.optimizers.AdamW(
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model_ = model
        self.n_features_in_ = n_features
        self._out_dim = out_dim
        self.parameter_count_ = int(model.count_params())

    def fit(self, X, y, **kwargs):
        from tensorflow import keras

        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        n_classes = max(2, len(self.classes_))

        self._build_and_compile(X_arr.shape[1], out_dim=n_classes)

        val_split = 0.15 if len(X_arr) >= 20 else 0.0
        callbacks = []
        if val_split > 0:
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                )
            )

        self.model_.fit(
            X_arr,
            y_idx.astype(np.int32),
            epochs=self.epochs,
            batch_size=min(self.batch_size, max(8, len(X_arr))),
            validation_split=val_split,
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict_proba(self, X):
        self._ensure_model()
        X_arr = np.asarray(X, dtype=np.float32)
        probs = self.model_.predict(X_arr, verbose=0)
        return probs[:, : len(self.classes_)]

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]

    def score(self, X, y, sample_weight=None):
        preds = self.predict(X)
        return float(accuracy_score(y, preds, sample_weight=sample_weight))


class TabularAutoencoderAnomalyDetector(_BaseTabularResNet):
    """4M+ parameter deep autoencoder for unsupervised anomaly detection."""

    def __init__(
        self,
        width: int = 1024,
        num_blocks: int = 4,
        dropout_rate: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        batch_size: int = 64,
        contamination: float = 0.05,
        random_state: int = 42,
    ):
        super().__init__(
            width=width,
            num_blocks=num_blocks,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            random_state=random_state,
        )
        self.contamination = contamination
        self.threshold_: float = 0.0

    def _build_and_compile(self, n_features: int, out_dim: int):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.keras.utils.set_random_seed(self.random_state)
        inputs, head = _build_resnet_backbone(
            n_features=n_features,
            width=self.width,
            num_blocks=self.num_blocks,
            dropout_rate=self.dropout_rate,
        )
        reconstructed = layers.Dense(n_features, activation="linear", name="recon_head")(head)
        model = keras.Model(inputs=inputs, outputs=reconstructed, name="plantiq_tabular_autoencoder")
        optimizer = keras.optimizers.AdamW(
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        model.compile(optimizer=optimizer, loss="mse")
        self.model_ = model
        self.n_features_in_ = n_features
        self._out_dim = n_features
        self.parameter_count_ = int(model.count_params())

    def fit(self, X, y=None, **kwargs):
        from tensorflow import keras

        X_arr = np.asarray(X, dtype=np.float32)
        self._build_and_compile(X_arr.shape[1], out_dim=X_arr.shape[1])

        val_split = 0.15 if len(X_arr) >= 20 else 0.0
        callbacks = []
        if val_split > 0:
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True
                )
            )

        self.model_.fit(
            X_arr,
            X_arr,
            epochs=self.epochs,
            batch_size=min(self.batch_size, max(8, len(X_arr))),
            validation_split=val_split,
            callbacks=callbacks,
            verbose=0,
        )
        errors = self.reconstruction_error(X_arr)
        self.threshold_ = float(np.quantile(errors, 1.0 - self.contamination))
        return self

    def reconstruction_error(self, X) -> np.ndarray:
        self._ensure_model()
        X_arr = np.asarray(X, dtype=np.float32)
        recon = self.model_.predict(X_arr, verbose=0)
        return np.mean((X_arr - recon) ** 2, axis=1)

    def predict(self, X) -> np.ndarray:
        """Return 1 for inliers, -1 for anomalies (matching IsolationForest)."""
        errors = self.reconstruction_error(X)
        return np.where(errors > self.threshold_, -1, 1)
