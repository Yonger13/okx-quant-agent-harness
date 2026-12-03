"""Native deterministic Strategy protocol and built-in benchmark baselines."""

from okxquant.strategy.protocol import (
    BuyAndHoldBaselineStrategy,
    FixedSmaBaselineStrategy,
    NoTradeBaselineStrategy,
    Strategy,
    StrategyContext,
)

__all__ = [
    "BuyAndHoldBaselineStrategy",
    "FixedSmaBaselineStrategy",
    "NoTradeBaselineStrategy",
    "Strategy",
    "StrategyContext",
]
