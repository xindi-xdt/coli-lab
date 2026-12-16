"""Check frame data without starting Chrome or FFmpeg."""

import unittest

import numpy as np

from utils import video


class VideoTests(unittest.TestCase):
    def test_synchronized_samples(self):
        # Three video frames. The middle frame falls closest to the third record.
        time = np.array([0.0, 0.01, 0.04, 0.08, 0.1])
        data = {
            'c': np.arange(20).reshape(5, 2, 2),
            's': np.linspace(0, 1, 10).reshape(5, 2),
            'cw': np.array([[0, 0], [1, 1], [1, 0], [0, 0], [1, 1]], dtype=bool),
        }
        frames = video._frames(time, data)
        indices = [0, 2, 4]
        np.testing.assert_array_equal(frames['time'], time[indices])
        np.testing.assert_array_equal(frames['positions'], data['c'][indices])
        np.testing.assert_array_equal(frames['tumbling'], data['cw'][indices])
        np.testing.assert_allclose(frames['meanS'], data['s'][indices].mean(axis=1))
        np.testing.assert_allclose(frames['pTumble'], [0, 0.5, 1])

    def test_mean_only_recording(self):
        data = {'s': np.ones(2), 'c': np.zeros((2, 2, 1)), 'cw': np.zeros((2, 1))}
        with self.assertRaisesRegex(ValueError, 'metric=None'):
            video._frames([0, 1], data)
