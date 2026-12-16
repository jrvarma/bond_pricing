import numpy as np

from bond_pricing import make_zero_price_fun


def test_knot_maturities_are_in_years():
    for freq in (1, 2, 4):
        dates = np.arange(1, 5 * freq + 1) / freq
        for kind in ("par", "zero"):
            knots = {kind + "_at_knots": ([0, 5, 10], [.02, .04, .06])}
            coupons = {kind + "_at_coupon_dates": .02 + .004 * dates}
            curve = make_zero_price_fun(freq=freq, **knots)
            expected = make_zero_price_fun(freq=freq, **coupons)
            np.testing.assert_allclose(curve(dates), expected(dates))
