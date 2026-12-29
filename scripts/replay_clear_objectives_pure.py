"""Replay the current objective suite with the pure risk-externality Balance."""
import replay_clear_objectives as base
from check_balance_formula_v2 import PureBalanceRouter

base.BalanceRouter = PureBalanceRouter
base.OUT = base.ev.CODE_DIR / "results" / "clear_objectives_pure"

if __name__ == "__main__":
    base.main()
