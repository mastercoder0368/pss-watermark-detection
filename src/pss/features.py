"""
Feature extraction for PSS watermark detection.

This module implements the 20-dimensional feature extraction:
- Z-score statistics (8 features)
- Run-length statistics (6 features)
- Run-frequency statistics (6 features)
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Feature extractor for PSS method.

    Extracts 20-dimensional static features from binary sequences:
    - Z-score statistics: mean, var, min, max, skew, kurtosis + autocorr(1,2)
    - Run-length statistics: mean, var, min, max, skew, kurtosis
    - Run-frequency statistics: mean, var, min, max, skew, kurtosis

    Attributes:
        window_size: Size of rolling window
        stride: Stride between windows
        gamma: Greenlist proportion for z-score computation

    Example:
        >>> extractor = FeatureExtractor(window_size=50, stride=10)
        >>> features = extractor.extract(binary_sequence)
    """

    def __init__(
            self,
            window_size: int = 50,
            stride: int = 10,
            gamma: float = 0.25,
            non_fragmenting: bool = True
    ):
        """
        Initialize feature extractor.

        Args:
            window_size: Size of rolling window
            stride: Stride between windows
            gamma: Greenlist proportion for z-score computation
            non_fragmenting: Whether to adjust windows to avoid fragmenting runs
        """
        self.window_size = window_size
        self.stride = stride
        self.gamma = gamma
        self.non_fragmenting = non_fragmenting

        logger.debug(
            f"Initialized FeatureExtractor: window={window_size}, stride={stride}"
        )

    def _compute_z_score(self, binary_seq: List[int]) -> float:
        """Compute z-score for a binary sequence."""
        if len(binary_seq) == 0:
            return 0.0

        n = len(binary_seq)
        green_count = sum(binary_seq)

        expected = n * self.gamma
        std = np.sqrt(n * self.gamma * (1 - self.gamma))

        if std == 0:
            return 0.0

        return (green_count - expected) / std

    def _extract_runs(self, binary_seq: List[int]) -> Tuple[List[int], List[int]]:
        """
        Extract green and red runs from binary sequence.

        Args:
            binary_seq: Binary sequence (0s and 1s)

        Returns:
            Tuple of (green_run_lengths, red_run_lengths)
        """
        if len(binary_seq) == 0:
            return [], []

        green_runs = []
        red_runs = []

        current_run = 1
        current_value = binary_seq[0]

        for i in range(1, len(binary_seq)):
            if binary_seq[i] == current_value:
                current_run += 1
            else:
                # Save completed run
                if current_value == 1:
                    green_runs.append(current_run)
                else:
                    red_runs.append(current_run)

                # Start new run
                current_run = 1
                current_value = binary_seq[i]

        # Save final run
        if current_value == 1:
            green_runs.append(current_run)
        else:
            red_runs.append(current_run)

        return green_runs, red_runs

    def _compute_stats(self, values: List[float]) -> Dict[str, float]:
        """
        Compute statistical measures for a list of values.

        Returns dict with: mean, var, min, max, skew, kurtosis
        """
        if len(values) == 0:
            return {
                "mean": 0.0,
                "var": 0.0,
                "min": 0.0,
                "max": 0.0,
                "skew": 0.0,
                "kurtosis": 0.0,
            }

        values = np.array(values)

        return {
            "mean": float(np.mean(values)),
            "var": float(np.var(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "skew": float(stats.skew(values)) if len(values) > 2 else 0.0,
            "kurtosis": float(stats.kurtosis(values)) if len(values) > 3 else 0.0,
        }

    def _compute_autocorrelation(
            self,
            values: List[float],
            lag: int = 1
    ) -> float:
        """Compute autocorrelation at specified lag."""
        if len(values) <= lag:
            return 0.0

        values = np.array(values)
        n = len(values)
        mean = np.mean(values)
        var = np.var(values)

        if var == 0:
            return 0.0

        autocorr = np.sum((values[:n - lag] - mean) * (values[lag:] - mean)) / (n * var)
        return float(autocorr)

    def extract_rolling_z_scores(
            self,
            binary_seq: List[int]
    ) -> List[float]:
        """
        Extract z-scores from rolling windows.

        Args:
            binary_seq: Binary sequence

        Returns:
            List of z-scores for each window
        """
        if len(binary_seq) < self.window_size:
            # Return single z-score for entire sequence
            return [self._compute_z_score(binary_seq)]

        z_scores = []

        for start in range(0, len(binary_seq) - self.window_size + 1, self.stride):
            end = start + self.window_size
            window = binary_seq[start:end]
            z = self._compute_z_score(window)
            z_scores.append(z)

        return z_scores

    def extract_static_features(
            self,
            binary_seq: List[int]
    ) -> np.ndarray:
        """
        Extract 20-dimensional static features from binary sequence.

        Features (20 total):
        - Z-score stats: mean, var, min, max, skew, kurtosis (6)
        - Z-score autocorr: lag1, lag2 (2)
        - Run-length stats: mean, var, min, max, skew, kurtosis (6)
        - Run-freq stats: mean, var, min, max, skew, kurtosis (6)

        Args:
            binary_seq: Binary sequence

        Returns:
            20-dimensional feature vector
        """
        features = []

        # 1. Extract rolling z-scores and compute statistics (8 features)
        z_scores = self.extract_rolling_z_scores(binary_seq)
        z_stats = self._compute_stats(z_scores)
        features.extend([
            z_stats["mean"],
            z_stats["var"],
            z_stats["min"],
            z_stats["max"],
            z_stats["skew"],
            z_stats["kurtosis"],
        ])

        # Add autocorrelation
        features.append(self._compute_autocorrelation(z_scores, lag=1))
        features.append(self._compute_autocorrelation(z_scores, lag=2))

        # 2. Extract run-length statistics (6 features)
        green_runs, red_runs = self._extract_runs(binary_seq)
        all_runs = green_runs + red_runs
        run_stats = self._compute_stats(all_runs)
        features.extend([
            run_stats["mean"],
            run_stats["var"],
            run_stats["min"],
            run_stats["max"],
            run_stats["skew"],
            run_stats["kurtosis"],
        ])

        # 3. Extract run-frequency statistics (6 features)
        # Frequency = count of runs of each length
        if all_runs:
            run_counts = {}
            for run in all_runs:
                run_counts[run] = run_counts.get(run, 0) + 1
            run_freqs = list(run_counts.values())
        else:
            run_freqs = [0]

        freq_stats = self._compute_stats(run_freqs)
        features.extend([
            freq_stats["mean"],
            freq_stats["var"],
            freq_stats["min"],
            freq_stats["max"],
            freq_stats["skew"],
            freq_stats["kurtosis"],
        ])

        return np.array(features, dtype=np.float32)

    def extract(
            self,
            binary_seq: List[int]
    ) -> np.ndarray:
        """
        Extract features from binary sequence.

        Alias for extract_static_features().

        Args:
            binary_seq: Binary sequence

        Returns:
            20-dimensional feature vector
        """
        return self.extract_static_features(binary_seq)

    def extract_batch(
            self,
            binary_sequences: List[List[int]]
    ) -> np.ndarray:
        """
        Extract features from multiple binary sequences.

        Args:
            binary_sequences: List of binary sequences

        Returns:
            Feature matrix of shape (n_samples, 20)
        """
        features = []
        for seq in binary_sequences:
            feat = self.extract_static_features(seq)
            features.append(feat)
        return np.array(features)

    @staticmethod
    def get_feature_names() -> List[str]:
        """Get names of the 20 features."""
        return [
            # Z-score statistics (8)
            "z_mean", "z_var", "z_min", "z_max", "z_skew", "z_kurtosis",
            "z_autocorr_1", "z_autocorr_2",
            # Run-length statistics (6)
            "run_mean", "run_var", "run_min", "run_max", "run_skew", "run_kurtosis",
            # Run-frequency statistics (6)
            "freq_mean", "freq_var", "freq_min", "freq_max", "freq_skew", "freq_kurtosis",
        ]


# =============================================================================
# Convenience Functions
# =============================================================================

def extract_features(
        binary_seq: List[int],
        window_size: int = 50,
        stride: int = 10,
        gamma: float = 0.25
) -> np.ndarray:
    """
    Convenience function to extract features.

    Args:
        binary_seq: Binary sequence
        window_size: Rolling window size
        stride: Window stride
        gamma: Greenlist proportion

    Returns:
        20-dimensional feature vector
    """
    extractor = FeatureExtractor(
        window_size=window_size,
        stride=stride,
        gamma=gamma
    )
    return extractor.extract(binary_seq)