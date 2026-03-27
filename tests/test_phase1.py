"""
Phase 1 tests for OpenAlpha.

Covers:
- SignalMetadata validation
- DuckDBSignalRegistry CRUD
- DSRCorrection math
- FeatureSpec safety check
- SignalValidator warnings
"""
from __future__ import annotations

import numpy as np
import pytest

from openalpha.core import (
    DSRCorrection,
    DuckDBSignalRegistry,
    FeatureSpec,
    SignalMetadata,
    SignalValidator,
)


def _make_signal(name: str = "test_signal", sharpe_raw: float = 1.5, sharpe_dsr: float = 0.9) -> SignalMetadata:
    return SignalMetadata(
        name=name,
        hypothesis_text="Momentum effect on SPY",
        features_used=["ret_1d", "vol_20d"],
        is_oos=True,
        sharpe_raw=sharpe_raw,
        sharpe_dsr=sharpe_dsr,
        n_trades=150,
        start_date="2018-01-01",
        end_date="2023-12-31",
        ticker="SPY",
    )


# 1. SignalMetadata

class TestSignalMetadata:
    def test_valid_creation(self):
        sig = _make_signal()
        assert sig.name == "test_signal"
        assert sig.ticker == "SPY"
        assert sig.features_used == ["ret_1d", "vol_20d"]

    def test_missing_required_field(self):
        with pytest.raises(Exception):
            SignalMetadata(  # type: ignore[call-arg]
                hypothesis_text="x",
                features_used=[],
                is_oos=False,
                sharpe_raw=1.0,
                sharpe_dsr=0.5,
                n_trades=10,
                start_date="2020-01-01",
                end_date="2021-01-01",
                ticker="SPY",
            )

    def test_features_used_is_list(self):
        sig = _make_signal()
        assert isinstance(sig.features_used, list)

    def test_is_oos_bool(self):
        sig = _make_signal()
        assert isinstance(sig.is_oos, bool)

    def test_sharpe_fields_are_float(self):
        sig = _make_signal(sharpe_raw=2.0, sharpe_dsr=1.1)
        assert isinstance(sig.sharpe_raw, float)
        assert isinstance(sig.sharpe_dsr, float)


# 2. DuckDBSignalRegistry

class TestDuckDBSignalRegistry:
    def setup_method(self):
        self.registry = DuckDBSignalRegistry(db_path=":memory:")

    def test_save_and_load(self):
        sig = _make_signal("alpha_001")
        self.registry.save(sig)
        loaded = self.registry.load("alpha_001")
        assert loaded.name == "alpha_001"
        assert loaded.sharpe_raw == pytest.approx(1.5)

    def test_load_missing_raises(self):
        with pytest.raises(KeyError):
            self.registry.load("nonexistent")

    def test_list_all_empty(self):
        assert self.registry.list_all() == []

    def test_list_all_multiple(self):
        self.registry.save(_make_signal("s1"))
        self.registry.save(_make_signal("s2"))
        all_signals = self.registry.list_all()
        assert len(all_signals) == 2
        names = {s.name for s in all_signals}
        assert names == {"s1", "s2"}

    def test_leaderboard_sorted(self):
        self.registry.save(_make_signal("low", sharpe_dsr=0.3))
        self.registry.save(_make_signal("high", sharpe_dsr=1.8))
        self.registry.save(_make_signal("mid", sharpe_dsr=0.9))
        df = self.registry.get_leaderboard()
        assert list(df["name"]) == ["high", "mid", "low"]

    def test_save_overwrites(self):
        self.registry.save(_make_signal("dup", sharpe_dsr=0.5))
        self.registry.save(_make_signal("dup", sharpe_dsr=1.2))
        loaded = self.registry.load("dup")
        assert loaded.sharpe_dsr == pytest.approx(1.2)

    def test_leaderboard_empty_df(self):
        df = self.registry.get_leaderboard()
        assert df.empty

    def test_features_roundtrip(self):
        sig = _make_signal("feat_test")
        self.registry.save(sig)
        loaded = self.registry.load("feat_test")
        assert loaded.features_used == ["ret_1d", "vol_20d"]


# 3. DSRCorrection

class TestDSRCorrection:
    def test_high_sharpe_high_dsr(self):
        dsr = DSRCorrection.compute_dsr(sharpe=3.0, n_trials=10, n_obs=252)
        assert dsr > 0.5, f"Expected DSR > 0.5 for strong signal, got {dsr}"

    def test_low_sharpe_low_dsr(self):
        dsr = DSRCorrection.compute_dsr(sharpe=0.1, n_trials=100, n_obs=252)
        assert dsr < 0.5, f"Expected DSR < 0.5 for weak signal, got {dsr}"

    def test_dsr_in_unit_interval(self):
        for sr in [-1.0, 0.0, 0.5, 2.0, 5.0]:
            dsr = DSRCorrection.compute_dsr(sharpe=sr, n_trials=20, n_obs=500)
            assert 0.0 <= dsr <= 1.0, f"DSR={dsr} out of [0,1] for SR={sr}"

    def test_dsr_zero_trials(self):
        dsr = DSRCorrection.compute_dsr(sharpe=2.0, n_trials=0, n_obs=252)
        assert dsr == 0.0

    def test_fdr_bh_all_significant(self):
        p_values = np.array([0.001, 0.002, 0.003])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert reject.all()

    def test_fdr_bh_none_significant(self):
        p_values = np.array([0.9, 0.95, 0.99])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert not reject.any()

    def test_fdr_bh_mixed(self):
        p_values = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
        reject = DSRCorrection.fdr_bh(p_values, alpha=0.05)
        assert reject[:3].all()
        assert not reject[3:].any()

    def test_fdr_bh_empty(self):
        result = DSRCorrection.fdr_bh(np.array([]), alpha=0.05)
        assert len(result) == 0


# 4. FeatureSpec & SignalValidator

class TestFeatureSpec:
    def test_valid_spec(self):
        spec = FeatureSpec(
            feature_names=["ret_1d"],
            compute_code="ret_1d = close.pct_change(1)",
            lookback_days=2,
        )
        assert spec.lookback_days == 2

    def test_lookback_must_be_positive(self):
        with pytest.raises(Exception):
            FeatureSpec(feature_names=[], compute_code="pass", lookback_days=0)


class TestSignalValidator:
    def test_safe_code_passes(self):
        spec = FeatureSpec(
            feature_names=["ret"],
            compute_code="ret = close / close.shift(1) - 1",
            lookback_days=5,
        )
        assert SignalValidator.validate_feature_spec(spec) is True

    def test_import_rejected(self):
        spec = FeatureSpec(
            feature_names=[],
            compute_code="import os",
            lookback_days=1,
        )
        assert SignalValidator.validate_feature_spec(spec) is False

    def test_exec_rejected(self):
        spec = FeatureSpec(
            feature_names=[],
            compute_code="exec('print(1)')",
            lookback_days=1,
        )
        assert SignalValidator.validate_feature_spec(spec) is False

    def test_syntax_error_rejected(self):
        spec = FeatureSpec(
            feature_names=[],
            compute_code="def f(: pass",
            lookback_days=1,
        )
        assert SignalValidator.validate_feature_spec(spec) is False

    def test_validate_signal_good(self):
        sig = _make_signal()
        warnings = SignalValidator.validate_signal(sig)
        assert warnings == []

    def test_validate_signal_low_trades(self):
        sig = _make_signal()
        sig2 = sig.model_copy(update={"n_trades": 5})
        warnings = SignalValidator.validate_signal(sig2)
        assert any("n_trades" in w for w in warnings)

    def test_validate_signal_not_oos(self):
        sig = _make_signal()
        sig2 = sig.model_copy(update={"is_oos": False})
        warnings = SignalValidator.validate_signal(sig2)
        assert any("out-of-sample" in w for w in warnings)

    def test_validate_signal_negative_sharpe(self):
        sig = _make_signal(sharpe_raw=-0.5, sharpe_dsr=-0.1)
        warnings = SignalValidator.validate_signal(sig)
        assert any("sharpe_raw" in w for w in warnings)
