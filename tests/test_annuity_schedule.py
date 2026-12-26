import unittest

import numpy as np
from numpy.testing import assert_allclose

from bond_pricing.present_value import (
    annuity_instalment_breakup as schedule, annuity_periods)


class ScheduleTests(unittest.TestCase):
    def test_zero_interest_balloon(self):
        assert_allclose(annuity_periods(
            0., instalment=1000, pv=100000, terminal_payment=99000), 1)

    def test_negative_rate(self):
        assert_allclose(annuity_periods(
            [-.1, .1], instalment=[90., 110.], pv=100), [1, 1])
        self.assertTrue(np.isnan(annuity_periods(-.1, instalment=90, pv=-100)))

    def test_due_interest(self):
        rows = schedule(.1, 2, pv=210000, immediate_start=True, period_no=[1, 2])
        assert_allclose(rows['Instalment'], 110000)
        assert_allclose(rows['Interest Part'], [0, 10000])
        assert_allclose(rows['Closing Principal'], [100000, 0], atol=1e-8)

    def test_terminal_amounts(self):
        assert_allclose(schedule(.1, 1, pv=100000, fv=55000)['Instalment'], 165000)
        rows = schedule(.1, 1, pv=100000, terminal_payment=55000)
        assert_allclose(rows['Instalment'], 55000)
        assert_allclose(rows['Closing Principal'], 55000)
