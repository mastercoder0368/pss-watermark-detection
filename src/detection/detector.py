"""
Watermark detection and binary sequence extraction.

This module provides functionality for detecting watermarks in text
by extracting binary (green/red) token sequences and computing z-scores.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from tqdm import tqdm

from ..watermarking.greenlist import GreenlistWatermark

logger = logging.getLogger(__name__)


class WatermarkDetector:
    """
    Watermark detector with binary sequence extraction.
    
    This class detects watermarks by extracting binary sequences
    (green/red tokens) and computing statistical measures.
    
    Attributes:
        gamma: Greenlist proportion (must match watermarking)
        hash_key: Hash key (must match watermarking)
        
    Example:
        >>> detector = WatermarkDetector(gamma=0.25)
        >>> result = detector.detect(text)
        >>> print(f"Z-score: {result['z_score']:.2f}")
    """
    
    def __init__(
        self,
        gamma: float = 0.25,
        hash_key: int = 15485863,
        seeding_scheme: str = "selfhash",
        tokenizer_name: str = "meta-llama/Meta-Llama-3-8B",
        z_threshold: float = 4.0,
        device: str = "cpu"
    ):
        """
        Initialize the detector.
        
        Args:
            gamma: Greenlist proportion (must match watermarking)
            hash_key: Hash key (must match watermarking)
            seeding_scheme: Seeding scheme (must match watermarking)
            tokenizer_name: Tokenizer for text processing
            z_threshold: Z-score threshold for detection decision
            device: Device for computation
        """
        self.gamma = gamma
        self.hash_key = hash_key
        self.seeding_scheme = seeding_scheme
        self.tokenizer_name = tokenizer_name
        self.z_threshold = z_threshold
        self.device = device
        
        # Initialize watermark (for greenlist computation)
        self.watermark = GreenlistWatermark(
            gamma=gamma,
            delta=0,  # Delta not used for detection
            hash_key=hash_key,
            seeding_scheme=seeding_scheme,
            device=device
        )
        
        # Lazy load tokenizer
        self._tokenizer = None
        
        logger.info(
            f"Initialized WatermarkDetector: gamma={gamma}, "
            f"threshold={z_threshold}"
        )
    
    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer: {self.tokenizer_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name,
                trust_remote_code=True
            )
        return self._tokenizer
    
    def extract_binary_sequence(
        self,
        text: str,
        return_tokens: bool = False
    ) -> Union[List[int], Tuple[List[int], List[int]]]:
        """
        Extract binary (green/red) sequence from text.
        
        Args:
            text: Input text
            return_tokens: Whether to also return token IDs
            
        Returns:
            If return_tokens=False: List of 1s (green) and 0s (red)
            If return_tokens=True: Tuple of (binary_sequence, token_ids)
        """
        # Tokenize
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        vocab_size = self.tokenizer.vocab_size
        
        # Extract binary sequence
        binary_seq = self.watermark.get_binary_sequence(token_ids, vocab_size)
        
        if return_tokens:
            return binary_seq, token_ids
        return binary_seq
    
    def compute_z_score(
        self,
        binary_sequence: List[int]
    ) -> float:
        """
        Compute z-score from binary sequence.
        
        Args:
            binary_sequence: List of 1s (green) and 0s (red)
            
        Returns:
            Z-score statistic
        """
        if len(binary_sequence) == 0:
            return 0.0
        
        green_count = sum(binary_sequence)
        total_count = len(binary_sequence)
        
        return self.watermark.compute_z_score(green_count, total_count)
    
    def detect(
        self,
        text: str,
        return_details: bool = True
    ) -> Dict[str, Any]:
        """
        Detect watermark in text.
        
        Args:
            text: Input text
            return_details: Whether to return detailed statistics
            
        Returns:
            Dictionary with detection results:
                - is_watermarked: Boolean detection decision
                - z_score: Z-score statistic
                - green_ratio: Proportion of green tokens
                - binary_sequence: Binary sequence (if return_details)
                - token_count: Number of tokens
        """
        # Extract binary sequence
        binary_seq, token_ids = self.extract_binary_sequence(
            text, return_tokens=True
        )
        
        # Compute statistics
        total_count = len(binary_seq)
        green_count = sum(binary_seq) if binary_seq else 0
        green_ratio = green_count / total_count if total_count > 0 else 0
        z_score = self.compute_z_score(binary_seq)
        
        # Detection decision
        is_watermarked = z_score > self.z_threshold
        
        result = {
            "is_watermarked": is_watermarked,
            "z_score": z_score,
            "green_ratio": green_ratio,
            "green_count": green_count,
            "token_count": total_count,
        }
        
        if return_details:
            result["binary_sequence"] = binary_seq
        
        return result
    
    def detect_batch(
        self,
        texts: List[str],
        show_progress: bool = True,
        return_details: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Detect watermarks in multiple texts.
        
        Args:
            texts: List of texts
            show_progress: Whether to show progress bar
            return_details: Whether to return detailed statistics
            
        Returns:
            List of detection results
        """
        results = []
        
        iterator = texts
        if show_progress:
            iterator = tqdm(texts, desc="Detecting watermarks")
        
        for text in iterator:
            result = self.detect(text, return_details=return_details)
            results.append(result)
        
        return results
    
    def extract_d_files(
        self,
        texts_by_depth: Dict[int, List[str]],
        output_dir: str,
        text_type: str = "ai",
        show_progress: bool = True
    ) -> Dict[int, List[List[int]]]:
        """
        Extract D-files (binary sequences at each depth).
        
        This is the main method for creating detection files used
        in PSS analysis.
        
        Args:
            texts_by_depth: Dict mapping depth -> list of texts
                {0: [original texts], 1: [D1 texts], ...}
            output_dir: Directory to save D-files
            text_type: Type of text ('ai' or 'human')
            show_progress: Whether to show progress bar
            
        Returns:
            Dict mapping depth -> list of binary sequences
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        d_files = {}
        
        for depth, texts in texts_by_depth.items():
            logger.info(f"Extracting D{depth} for {text_type}")
            
            binary_sequences = []
            
            iterator = texts
            if show_progress:
                iterator = tqdm(texts, desc=f"D{depth}")
            
            for text in iterator:
                binary_seq = self.extract_binary_sequence(text)
                binary_sequences.append(binary_seq)
            
            d_files[depth] = binary_sequences
            
            # Save to file
            prefix = "AI" if text_type == "ai" else "HU"
            output_path = output_dir / f"{prefix}_D{depth}.npy"
            np.save(output_path, np.array(binary_sequences, dtype=object))
            logger.info(f"Saved {output_path}")
        
        return d_files
    
    def load_d_file(
        self,
        filepath: Union[str, Path]
    ) -> List[List[int]]:
        """
        Load a D-file from disk.
        
        Args:
            filepath: Path to D-file
            
        Returns:
            List of binary sequences
        """
        data = np.load(filepath, allow_pickle=True)
        return [list(seq) for seq in data]


# =============================================================================
# Convenience Functions
# =============================================================================

def detect_watermark(
    text: str,
    gamma: float = 0.25,
    z_threshold: float = 4.0,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function to detect watermark in text.
    
    Args:
        text: Input text
        gamma: Greenlist proportion
        z_threshold: Z-score threshold
        **kwargs: Additional arguments for WatermarkDetector
        
    Returns:
        Detection result dictionary
    """
    detector = WatermarkDetector(
        gamma=gamma,
        z_threshold=z_threshold,
        **kwargs
    )
    return detector.detect(text)


def extract_binary_sequence(
    text: str,
    gamma: float = 0.25,
    **kwargs
) -> List[int]:
    """
    Convenience function to extract binary sequence.
    
    Args:
        text: Input text
        gamma: Greenlist proportion
        **kwargs: Additional arguments for WatermarkDetector
        
    Returns:
        Binary sequence (list of 0s and 1s)
    """
    detector = WatermarkDetector(gamma=gamma, **kwargs)
    return detector.extract_binary_sequence(text)


def compute_z_score(
    binary_sequence: List[int],
    gamma: float = 0.25
) -> float:
    """
    Convenience function to compute z-score.
    
    Args:
        binary_sequence: List of 0s and 1s
        gamma: Greenlist proportion
        
    Returns:
        Z-score statistic
    """
    detector = WatermarkDetector(gamma=gamma)
    return detector.compute_z_score(binary_sequence)