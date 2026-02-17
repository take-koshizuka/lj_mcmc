import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import lj_mcmc


class SmokeTest(unittest.TestCase):
    def test_short_chain(self) -> None:
        result = lj_mcmc.mcmc_chain(
            n=8,
            rm=1.0,
            epsilon=1.0,
            tau=1.0,
            step_size=0.2,
            burnin=10,
            samples=5,
            thin=1,
            seed=123,
            init_scale=1.0,
            min_dist=0.6,
            confine_radius=0.0,
            adapt=False,
            target_accept=0.3,
            adapt_interval=10,
            adapt_scale=1.1,
            use_jit=False,
        )

        self.assertEqual(result.positions.shape, (5, 8, 3))
        self.assertEqual(result.energies.shape, (5,))
        self.assertTrue(np.isfinite(result.energies).all())
        self.assertGreaterEqual(result.acceptance_rate, 0.0)
        self.assertLessEqual(result.acceptance_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
