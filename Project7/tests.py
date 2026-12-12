"""Offline regression tests for the NOAA-19 audio pipeline."""

import unittest
import numpy as np
from fetch_metop import acquire
from process_metop import geometry
from validate import noise_control
from demodulate_apt import channels
from calculate_cno import predict


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.obs = acquire(True)

    def test_geometry(self):
        g = geometry(self.obs, np.arange(958.0))
        self.assertLess(abs(g["el_deg"].max() - self.obs["max_altitude"]), 1)
        self.assertLess(
            np.max(abs((np.gradient(g["range_m"]) - g["rate_mps"])[1:-1])), 1
        )
        self.assertTrue(g["rf_Hz"][0] > 0 > g["rf_Hz"][-1])

    def test_noise(self):
        self.assertTrue(noise_control())

    def test_layout(self):
        a, b = channels(np.arange(2080)[None, :])
        self.assertEqual((a.size, b.size, a.min(), b.max()), (909, 909, 86, 2034))

    def test_distance(self):
        self.assertAlmostEqual(
            predict(1e6, 137.1e6)[1] - predict(2e6, 137.1e6)[1], 6.0206, places=4
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
