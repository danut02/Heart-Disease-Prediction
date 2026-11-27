
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_model(input_dim, learning_rate=0.001, weight_decay=0.0001):

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizers.l2(weight_decay)
        ),

        layers.Dropout(0.3),

        layers.Dense(
            32,
            activation="relu",
            kernel_regularizer=regularizers.l2(weight_decay)
        ),

        layers.Dropout(0.2),

        layers.Dense(1, activation="sigmoid")
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model
