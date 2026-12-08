
import os
import numpy as np
import tensorflow as tf
import tf2onnx
import onnx
import onnxruntime as ort
import joblib

from sklearn.preprocessing import StandardScaler

from src.model import build_model


def export_model(
    X,
    y,
    epochs=50,
    batch_size=16,
    output_dir="models"
):

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    os.makedirs(output_dir, exist_ok=True)

    print("\n========== FINAL MODEL TRAINING ==========")

    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # Build final model
    tf.keras.backend.clear_session()

    model = build_model(input_dim=X_scaled.shape[1])

    # Train model
    model.fit(
        X_scaled,
        y,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    # Save scaler
    scaler_path = os.path.join(output_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    # ONNX export
    print("\n========== ONNX EXPORT ==========")

    onnx_path = os.path.join(
        output_dir,
        "heart_disease_model.onnx"
    )

    input_signature = [
        tf.TensorSpec(
            shape=(None, X_scaled.shape[1]),
            dtype=tf.float32,
            name="input"
        )
    ]

    @tf.function(input_signature=input_signature)
    def serving_function(input_tensor):
        return model(input_tensor, training=False)

    model_proto, _ = tf2onnx.convert.from_function(
        serving_function,
        input_signature=input_signature,
        opset=13
    )

    onnx.checker.check_model(model_proto)
    onnx.save(model_proto, onnx_path)

    print("ONNX model exported successfully!")

    # ONNX Runtime verification
    print("\n========== ONNX VERIFICATION ==========")

    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    sample = X_scaled[:5]

    # Keras predictions
    keras_predictions = model.predict(
        sample,
        verbose=0
    )

    # ONNX predictions
    onnx_predictions = session.run(
        None,
        {input_name: sample}
    )[0]

    print("Keras predictions:")
    print(keras_predictions.flatten())

    print("\nONNX predictions:")
    print(onnx_predictions.flatten())

    # Compare predictions
    max_difference = np.max(
        np.abs(keras_predictions - onnx_predictions)
    )

    print(f"\nMaximum difference: {max_difference:.10f}")

    np.testing.assert_allclose(
        keras_predictions,
        onnx_predictions,
        rtol=1e-4,
        atol=1e-5
    )

    print("\nONNX verification successful!")

    return {
        "model": model,
        "onnx_path": onnx_path,
        "scaler_path": scaler_path,
        "max_difference": max_difference
    }
