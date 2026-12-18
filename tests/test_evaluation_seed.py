"""Evaluation derives the same draw from equivalent integer seed types."""

import warnings

import numpy as np
import pytest

from segrobust import evaluate


@pytest.mark.parametrize('value', [np.uint64(2**64 - 1), np.int64(-2**63),
                                  np.int64(7), np.uint32(123)])
def test_numpy_integer_seed_matches_python_int(value):
    image = np.full((16, 16, 3), 128, dtype=np.uint8)
    target = np.zeros(image.shape[:2], dtype=np.uint8)

    def run(seed):
        inputs = []

        def model(image):
            inputs.append(image.copy())
            return (image[..., 0] > 128).astype(np.uint8)

        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            result = evaluate(model, [image, image], [target, target], 2,
                              corruptions=['gaussian_noise', 'impulse_noise'],
                              severities=[1, 5], seed=seed)
        return inputs, result

    expected_inputs, expected_result = run(int(value))
    actual_inputs, actual_result = run(value)
    assert len(actual_inputs) == len(expected_inputs) == 10
    for actual, expected in zip(actual_inputs, expected_inputs):
        np.testing.assert_array_equal(actual, expected)
    assert actual_result == expected_result


@pytest.mark.parametrize('bad_seed', [1.25, '7', None, True, np.bool_(False),
                                      np.array(7)])
@pytest.mark.parametrize('corruptions', [[], ['gaussian_noise']])
def test_invalid_seed_is_rejected_before_model_or_progress(bad_seed, corruptions):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    target = np.zeros(image.shape[:2], dtype=np.uint8)
    callbacks = []
    with pytest.raises(ValueError, match='seed must be an integer'):
        evaluate(lambda _: callbacks.append('model') or target,
                 [image], [target], 2, corruptions=corruptions, severities=[1],
                 seed=bad_seed, progress=callbacks.append)
    assert callbacks == []
