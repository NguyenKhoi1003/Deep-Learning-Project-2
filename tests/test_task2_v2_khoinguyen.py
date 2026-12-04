import numpy as np
from sklearn.preprocessing import MinMaxScaler

from task2_model_v2_khoinguyen import build_model
from task2_preprocessing_khoinguyen import inverse_target


def test_forecast_floor_is_zero_in_original_units():
    # Train minimum > 0: clipping scaled predictions at 0 would wrongly return 140.
    scaler = MinMaxScaler().fit(np.array([[140.0], [22634.0]]))
    model = build_model(float(scaler.min_[0]))
    model.get_layer("predicted_change").bias.assign(np.array([-1.0]))
    history = np.full((2, 24, 5), 0.1, dtype=np.float32)
    calendar = np.zeros((2, 5, 4), dtype=np.float32)
    prediction = model.predict([history, calendar], verbose=0)
    restored = inverse_target(prediction, scaler)
    np.testing.assert_allclose(restored, 0, atol=1e-4)
