"""Lee-Ready tick rule: sign convention, no lookahead, accuracy."""
import numpy as np
import pandas as pd

from src.lee_ready import classification_accuracy, tick_rule_sign, true_side


def test_tick_rule_sign_convention():
    # +1 on up-tick, -1 on down-tick, carry previous sign on zero-tick
    prices = np.array([100.0, 101.0, 100.0, 100.0, 102.0])
    assert list(tick_rule_sign(prices)) == [1, 1, -1, -1, 1]


def test_tick_rule_zero_ticks_carry_previous_sign():
    prices = np.array([100.0, 100.0, 100.0])
    # first trade defaults to +1, zeros carry it
    assert list(tick_rule_sign(prices)) == [1, 1, 1]


def test_true_side_from_is_buyer_maker():
    # buyer is maker -> seller aggressed -> -1
    assert list(true_side(np.array([True, False, True]))) == [-1, 1, -1]


def test_tick_rule_has_no_lookahead():
    """Perturbing prices after index k must not change signs up to k."""
    prices = np.array([100.0, 101.0, 99.5, 100.0, 102.0, 101.0, 103.0])
    base = tick_rule_sign(prices)

    perturbed = prices.copy()
    perturbed[5:] = perturbed[5:] * 0.01
    after = tick_rule_sign(perturbed)

    assert list(base[:5]) == list(after[:5])


def test_classification_accuracy():
    actual = np.array([1, -1, 1, -1])
    assert classification_accuracy(np.array([1, -1, 1, 1]), actual) == 0.75
    assert classification_accuracy(np.array([1, -1, 1, -1]), actual) == 1.0
