"""
OpenAlpha core -- Phase 1.

Classes
-------
SignalMetadata        Pydantic v2 model describing a backtested signal.
DuckDBSignalRegistry  Persist and query signals via DuckDB.
FeatureSpec           Pydantic model for feature computation specs.
DSRCorrection         Bailey & Lopez de Prado (2014) DSR + BH-FDR helpers.
SignalValidator       Validate FeatureSpec code safety and SignalMetadata.
"""
from __future__ import annotations

import ast
import math
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

# 1. SignalMetadata

class SignalMetadata(BaseModel):
    """Describes a backtested trading signal."""

    name: str
    hypothesis_text: str
    features_used: list[str]
    is_oos: bool
    sharpe_raw: float
    sharpe_dsr: float
    n_trades: int
    start_date: str
    end_date: str
    ticker: str


# 2. DuckDBSignalRegistry

class DuckDBSignalRegistry:
    """Persist SignalMetadata objects in a DuckDB database."""

    _CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS signals (
        name            VARCHAR PRIMARY KEY,
        hypothesis_text VARCHAR,
        features_used   VARCHAR,
        is_oos          BOOLEAN,
        sharpe_raw      DOUBLE,
        sharpe_dsr      DOUBLE,
        n_trades        INTEGER,
        start_date      VARCHAR,
        end_date        VARCHAR,
        ticker          VARCHAR
    )
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = duckdb.connect(db_path)
        self._conn.execute(self._CREATE_TABLE)

    def _to_row(self, signal: SignalMetadata) -> dict[str, Any]:
        d = signal.model_dump()
        d["features_used"] = ",".join(d["features_used"])
        return d

    def _from_row(self, row: tuple) -> SignalMetadata:
        cols = [
            "name", "hypothesis_text", "features_used",
            "is_oos", "sharpe_raw", "sharpe_dsr",
            "n_trades", "start_date", "end_date", "ticker",
        ]
        d = dict(zip(cols, row))
        features_raw = d["features_used"]
        d["features_used"] = [f for f in features_raw.split(",") if f] if features_raw else []
        return SignalMetadata(**d)

    def save(self, signal: SignalMetadata) -> None:
        """Insert or replace a signal."""
        row = self._to_row(signal)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO signals VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                row["name"], row["hypothesis_text"], row["features_used"],
                row["is_oos"], row["sharpe_raw"], row["sharpe_dsr"],
                row["n_trades"], row["start_date"], row["end_date"], row["ticker"],
            ],
        )

    def load(self, name: str) -> SignalMetadata:
        """Load a signal by name; raises KeyError if not found."""
        result = self._conn.execute(
            "SELECT * FROM signals WHERE name = ?", [name]
        ).fetchone()
        if result is None:
            raise KeyError(f"Signal '{name}' not found in registry.")
        return self._from_row(result)

    def list_all(self) -> list[SignalMetadata]:
        """Return all signals."""
        rows = self._conn.execute("SELECT * FROM signals").fetchall()
        return [self._from_row(r) for r in rows]

    def get_leaderboard(self) -> pd.DataFrame:
        """Return a DataFrame sorted by sharpe_dsr descending."""
        rows = self._conn.execute(
            "SELECT * FROM signals ORDER BY sharpe_dsr DESC"
        ).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "name", "hypothesis_text", "features_used",
                    "is_oos", "sharpe_raw", "sharpe_dsr",
                    "n_trades", "start_date", "end_date", "ticker",
                ]
            )
        signals = [self._from_row(r) for r in rows]
        records = []
        for s in signals:
            d = s.model_dump()
            d["features_used"] = ",".join(d["features_used"])
            records.append(d)
        return pd.DataFrame(records)


# 3. FeatureSpec

class FeatureSpec(BaseModel):
    """Specification for computing a set of features."""

    feature_names: list[str]
    compute_code: str = Field(..., description="Python snippet that computes features.")
    lookback_days: int = Field(..., gt=0)


# 4. DSRCorrection

class DSRCorrection:
    """
    Deflated Sharpe Ratio and FDR correction utilities.

    Reference: Bailey & Lopez de Prado (2014),
    "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
    Overfitting and Non-Normality".
    """

    @staticmethod
    def compute_dsr(
        sharpe: float,
        n_trials: int,
        n_obs: int,
        skewness: float = 0.0,
        kurtosis: float = 3.0,
    ) -> float:
        """
        Compute the Deflated Sharpe Ratio (DSR).

        Parameters
        ----------
        sharpe   : annualised (or same-period) Sharpe ratio of the strategy.
        n_trials : number of strategy trials / backtests attempted.
        n_obs    : number of observations (e.g. trading days) in the backtest.
        skewness : third standardised moment of returns (default 0).
        kurtosis : fourth standardised moment of returns (default 3, normal).

        Returns
        -------
        float -- probability (0 to 1) that the true SR > 0 after correction.
        """
        if n_trials <= 0 or n_obs <= 1:
            return 0.0

        euler_gamma = 0.5772156649
        if n_trials == 1:
            sr_benchmark = 0.0
        else:
            z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
            z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
            sr_benchmark = (1.0 - euler_gamma) * z1 + euler_gamma * z2

        var_sr = (
            (1.0 - skewness * sharpe + ((kurtosis - 1) / 4.0) * sharpe**2) / (n_obs - 1)
        )
        if var_sr <= 0:
            return 0.0

        z = (sharpe - sr_benchmark) / math.sqrt(var_sr)
        return float(stats.norm.cdf(z))

    @staticmethod
    def fdr_bh(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        """
        Benjamini-Hochberg false discovery rate correction.

        Returns a boolean array where True means the hypothesis is rejected
        (signal survives correction) at level alpha.
        """
        p = np.asarray(p_values, dtype=float)
        n = len(p)
        if n == 0:
            return np.array([], dtype=bool)

        order = np.argsort(p)
        ranked_p = p[order]
        thresholds = (np.arange(1, n + 1) / n) * alpha
        below = ranked_p <= thresholds

        reject = np.zeros(n, dtype=bool)
        if below.any():
            cutoff = np.where(below)[0].max()
            reject[order[: cutoff + 1]] = True
        return reject


# 5. SignalValidator

_SAFE_NODE_TYPES = {
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.Return, ast.If, ast.For, ast.While, ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare,
    ast.Call, ast.Attribute, ast.Subscript, ast.Index, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp,
    ast.GeneratorExp, ast.DictComp, ast.SetComp,
    ast.Constant, ast.Name, ast.Load, ast.Store, ast.Del,
    ast.And, ast.Or, ast.Not,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Pow, ast.LShift, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd,
    ast.MatMult,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Is, ast.IsNot, ast.In, ast.NotIn,
    ast.USub, ast.UAdd, ast.Invert,
    ast.Pass, ast.Break, ast.Continue,
    ast.arguments, ast.arg, ast.keyword,
    ast.withitem, ast.With,
    ast.Starred,
}

_DANGEROUS_NAMES = frozenset({
    "exec", "eval", "compile", "__import__", "open", "breakpoint",
    "input", "print",
    "os", "sys", "subprocess", "shutil", "pathlib",
})


class SignalValidator:
    """Validate FeatureSpec code safety and SignalMetadata quality."""

    @staticmethod
    def validate_feature_spec(spec: FeatureSpec) -> bool:
        """
        Return True if compute_code is syntactically valid and contains no
        obviously dangerous constructs; False otherwise.
        """
        try:
            tree = ast.parse(spec.compute_code, mode="exec")
        except SyntaxError:
            return False

        for node in ast.walk(tree):
            if type(node) not in _SAFE_NODE_TYPES:
                return False
            if isinstance(node, ast.Name) and node.id in _DANGEROUS_NAMES:
                return False
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return False

        return True

    @staticmethod
    def validate_signal(meta: SignalMetadata) -> list[str]:
        """
        Return a list of warning strings for potentially problematic signals.
        An empty list means no warnings.
        """
        warnings: list[str] = []

        if meta.sharpe_raw <= 0:
            warnings.append("sharpe_raw is non-positive -- signal may have no edge.")

        if meta.sharpe_dsr <= 0:
            warnings.append("sharpe_dsr is non-positive -- signal does not survive DSR correction.")

        if meta.sharpe_dsr > meta.sharpe_raw:
            warnings.append("sharpe_dsr exceeds sharpe_raw -- check DSR inputs.")

        if meta.n_trades < 30:
            warnings.append(
                f"n_trades={meta.n_trades} is very low -- statistical significance is questionable."
            )

        if not meta.is_oos:
            warnings.append("Signal has not been validated out-of-sample.")

        if not meta.features_used:
            warnings.append("features_used is empty -- no features recorded.")

        return warnings
