def build_lstm(sequence_length: int, feature_count: int):
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except Exception as exc:
        raise RuntimeError(f"TensorFlow is unavailable: {exc}")
    model = keras.Sequential([
        layers.Input(shape=(sequence_length, feature_count)),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mse")
    return model
