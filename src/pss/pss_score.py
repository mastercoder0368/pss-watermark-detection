"""
Pattern Stability Score (PSS) calculation.

PSS measures the stability of watermark features across different
paraphrasing depths. The key insight is that AI-generated watermarks
produce stable patterns across depths, while human text does not.

PSS_i = std(z_i^(1), z_i^(2), ..., z_i^(K))

Where z_i^(k) is the z-score of window i at paraphrase depth k.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import numpy as np
from scipy import stats

from .features import FeatureExtractor

logger = logging.getLogger(__name__)


class PSSCalculator:
    """
    Pattern Stability Score calculator.

    Computes PSS by measuring the stability of rolling-window z-scores
    across different paraphrase depths.

    Attributes:
        window_size: Size of rolling window
        stride: Stride between windows
        depth_range: Range of depths to use for PSS (e.g., (1, 8))

    Example:
        >>> calculator = PSSCalculator(window_size=50, stride=10)
        >>> pss_features = calculator.compute_pss(d_files)
    """

    def __init__(
            self,
            window_size: int = 50,
            stride: int = 10,
            gamma: float = 0.25,
            depth_range: Tuple[int, int] = (1, 8)
    ):
        """
        Initialize PSS calculator.

        Args:
            window_size: Size of rolling window
            stride: Stride between windows
            gamma: Greenlist proportion
            depth_range: Tuple of (min_depth, max_depth) for PSS computation
        """
        self.window_size = window_size
        self.stride = stride
        self.gamma = gamma
        self.depth_range = depth_range

        self.feature_extractor = FeatureExtractor(
            window_size=window_size,
            stride=stride,
            gamma=gamma
        )

        logger.info(
            f"Initialized PSSCalculator: window={window_size}, "
            f"stride={stride}, depths={depth_range}"
        )

    def _get_window_z_scores(
            self,
            binary_seq: List[int]
    ) -> np.ndarray:
        """
        Get z-scores for each rolling window.

        Args:
            binary_seq: Binary sequence

        Returns:
            Array of z-scores for each window
        """
        return np.array(
            self.feature_extractor.extract_rolling_z_scores(binary_seq)
        )

    def compute_pss_for_sample(
            self,
            d_sequences: Dict[int, List[int]]
    ) -> np.ndarray:
        """
        Compute PSS features for a single sample across depths.

        Args:
            d_sequences: Dict mapping depth -> binary sequence
                {0: D0_seq, 1: D1_seq, ..., 8: D8_seq}

        Returns:
            PSS feature vector (cross-depth stability statistics)
        """
        min_depth, max_depth = self.depth_range

        # Collect z-scores for each depth
        depth_z_scores = {}
        min_windows = float('inf')

        for depth in range(min_depth, max_depth + 1):
            if depth not in d_sequences:
                continue

            z_scores = self._get_window_z_scores(d_sequences[depth])
            depth_z_scores[depth] = z_scores
            min_windows = min(min_windows, len(z_scores))

        if len(depth_z_scores) == 0 or min_windows == 0:
            logger.warning("No valid z-scores for PSS computation")
            return np.zeros(6)  # Return zero features

        # Truncate all to same length
        for depth in depth_z_scores:
            depth_z_scores[depth] = depth_z_scores[depth][:min_windows]

        # Stack z-scores: shape (n_depths, n_windows)
        z_matrix = np.stack(list(depth_z_scores.values()), axis=0)

        # Compute PSS for each window (std across depths)
        pss_per_window = np.std(z_matrix, axis=0)

        # Compute statistics of PSS values
        pss_features = np.array([
            np.mean(pss_per_window),
            np.var(pss_per_window),
            np.min(pss_per_window),
            np.max(pss_per_window),
            stats.skew(pss_per_window) if len(pss_per_window) > 2 else 0.0,
            stats.kurtosis(pss_per_window) if len(pss_per_window) > 3 else 0.0,
        ], dtype=np.float32)

        return pss_features

    def compute_combined_features(
            self,
            d_sequences: Dict[int, List[int]],
            reference_depth: int = 0
    ) -> np.ndarray:
        """
        Compute combined PSS + static features for a sample.

        Args:
            d_sequences: Dict mapping depth -> binary sequence
            reference_depth: Depth to use for static features (usually 0)

        Returns:
            Combined feature vector (PSS + static)
        """
        # Compute PSS features (6 features)
        pss_features = self.compute_pss_for_sample(d_sequences)

        # Compute static features from reference depth (20 features)
        if reference_depth in d_sequences:
            static_features = self.feature_extractor.extract(
                d_sequences[reference_depth]
            )
        else:
            # Use first available depth
            first_depth = min(d_sequences.keys())
            static_features = self.feature_extractor.extract(
                d_sequences[first_depth]
            )

        # Combine: PSS (6) + Static (20) = 26 features
        combined = np.concatenate([pss_features, static_features])

        return combined

    def compute_pss_batch(
            self,
            d_files: Dict[int, List[List[int]]]
    ) -> np.ndarray:
        """
        Compute PSS features for a batch of samples.

        Args:
            d_files: Dict mapping depth -> list of binary sequences
                {0: [seq1, seq2, ...], 1: [...], ...}

        Returns:
            Feature matrix of shape (n_samples, n_features)
        """
        # Get number of samples
        first_depth = min(d_files.keys())
        n_samples = len(d_files[first_depth])

        features = []

        for i in range(n_samples):
            # Build d_sequences for this sample
            d_sequences = {}
            for depth, sequences in d_files.items():
                if i < len(sequences):
                    d_sequences[depth] = sequences[i]

            # Compute combined features
            feat = self.compute_combined_features(d_sequences)
            features.append(feat)

        return np.array(features)

    def load_and_compute(
            self,
            d_file_dir: str,
            text_type: str = "ai"
    ) -> np.ndarray:
        """
        Load D-files from directory and compute PSS features.

        Args:
            d_file_dir: Directory containing D-files
            text_type: Type of text ('ai' or 'human')

        Returns:
            Feature matrix
        """
        d_file_dir = Path(d_file_dir)
        prefix = "AI" if text_type == "ai" else "HU"

        # Load D-files
        d_files = {}
        for depth in range(9):  # D0 through D8
            filepath = d_file_dir / f"{prefix}_D{depth}.npy"
            if filepath.exists():
                data = np.load(filepath, allow_pickle=True)
                d_files[depth] = [list(seq) for seq in data]
                logger.info(f"Loaded {filepath}")

        if not d_files:
            raise FileNotFoundError(f"No D-files found in {d_file_dir}")

        return self.compute_pss_batch(d_files)

    @staticmethod
    def get_feature_names() -> List[str]:
        """Get names of all features (PSS + static)."""
        pss_names = [
            "pss_mean", "pss_var", "pss_min", "pss_max", "pss_skew", "pss_kurtosis"
        ]
        static_names = FeatureExtractor.get_feature_names()
        return pss_names + static_names


# =============================================================================
# Convenience Functions
# =============================================================================

def compute_pss(
        d_files: Dict[int, List[List[int]]],
        window_size: int = 50,
        stride: int = 10,
        gamma: float = 0.25
) -> np.ndarray:
    """
    Convenience function to compute PSS features.

    Args:
        d_files: Dict mapping depth -> list of binary sequences
        window_size: Rolling window size
        stride: Window stride
        gamma: Greenlist proportion

    Returns:
        Feature matrix
    """
    calculator = PSSCalculator(
        window_size=window_size,
        stride=stride,
        gamma=gamma
    )
    return calculator.compute_pss_batch(d_files)