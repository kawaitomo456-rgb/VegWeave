"""Sampling optimizations must preserve a uniform global priority sample."""
import unittest
import numpy as np
from runtime_utils import PrioritySampler


class SamplingTests(unittest.TestCase):
    def test_matches_global_random_priorities_across_many_blocks(self):
        data = np.column_stack((np.arange(100000), np.arange(100000)*2)).astype(float)
        sampler = PrioritySampler(137, 2, 42)
        sampler.update(data[:0])
        for start in range(0, len(data), 733):
            sampler.update(data[start:start+733])
        expected = np.argpartition(np.random.default_rng(42).random(len(data)), 136)[:137]
        np.testing.assert_array_equal(np.sort(sampler.values[:, 0]), np.sort(expected))
        self.assertEqual(len(sampler.keys), 137)

    def test_small_input_retains_every_value(self):
        sampler = PrioritySampler(100, 3, 42)
        data = np.arange(27).reshape(9, 3)
        sampler.update(data[:4])
        sampler.update(data[4:])
        np.testing.assert_array_equal(sampler.values, data)


if __name__ == "__main__":
    unittest.main()
