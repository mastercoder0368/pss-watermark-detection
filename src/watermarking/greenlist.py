"""
Greenlist watermarking implementation.

The greenlist method partitions the vocabulary into "green" and "red" lists
using a hash function seeded by previous token(s). During generation,
green tokens receive a logit bias, making them more likely to be selected.
"""

import logging
from typing import List, Optional, Tuple, Union
import hashlib

import torch
import numpy as np
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class GreenlistWatermark:
    """
    Greenlist watermarking scheme implementation.

    This class implements the vocabulary partitioning watermark from
    Kirchenbauer et al. (2023). It can be used during generation to
    apply watermarks, and during detection to check for watermarks.

    Attributes:
        gamma: Proportion of vocabulary in greenlist (0.0 to 1.0)
        delta: Logit bias added to green tokens during generation
        hash_key: Fixed key for hash function reproducibility
        seeding_scheme: Method for seeding hash ('selfhash', 'lefthash')

    Example:
        >>> watermark = GreenlistWatermark(gamma=0.25, delta=1.5)
        >>> greenlist = watermark.get_greenlist(prev_token_id, vocab_size)
        >>> is_green = watermark.is_green_token(token_id, prev_token_id, vocab_size)
    """

    def __init__(
            self,
            gamma: float = 0.25,
            delta: float = 1.5,
            hash_key: int = 15485863,
            seeding_scheme: str = "selfhash",
            device: str = "cuda"
    ):
        """
        Initialize the greenlist watermark.

        Args:
            gamma: Proportion of vocabulary in greenlist (default: 0.25)
            delta: Logit bias for green tokens (default: 1.5)
            hash_key: Hash key for reproducibility (default: 15485863)
            seeding_scheme: Seeding method ('selfhash' or 'lefthash')
            device: Device for tensor operations
        """
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.seeding_scheme = seeding_scheme
        self.device = device

        # Validate parameters
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be between 0 and 1, got {gamma}")
        if delta < 0:
            raise ValueError(f"delta must be non-negative, got {delta}")

        logger.info(
            f"Initialized GreenlistWatermark: gamma={gamma}, delta={delta}, "
            f"seeding={seeding_scheme}"
        )

    def _get_seed(self, context_tokens: List[int]) -> int:
        """
        Get hash seed from context tokens.

        Args:
            context_tokens: List of previous token IDs

        Returns:
            Integer seed for hash function
        """
        if self.seeding_scheme == "selfhash":
            # Use only the last token
            if len(context_tokens) == 0:
                return self.hash_key
            seed_token = context_tokens[-1]
        elif self.seeding_scheme == "lefthash":
            # Use multiple previous tokens
            seed_token = sum(context_tokens[-4:]) if context_tokens else 0
        else:
            raise ValueError(f"Unknown seeding scheme: {self.seeding_scheme}")

        # Combine with hash key
        seed = (seed_token * self.hash_key) % (2 ** 32)
        return seed

    def get_greenlist(
            self,
            context_tokens: Union[int, List[int]],
            vocab_size: int
    ) -> torch.Tensor:
        """
        Get the greenlist mask for a given context.

        Args:
            context_tokens: Previous token ID(s) for seeding
            vocab_size: Size of the vocabulary

        Returns:
            Boolean tensor of shape (vocab_size,) where True = green token
        """
        # Handle single token input
        if isinstance(context_tokens, int):
            context_tokens = [context_tokens]

        # Get seed
        seed = self._get_seed(context_tokens)

        # Generate random permutation
        rng = np.random.Generator(np.random.PCG64(seed))
        greenlist_size = int(vocab_size * self.gamma)

        # Random permutation of vocabulary indices
        permutation = rng.permutation(vocab_size)
        greenlist_ids = set(permutation[:greenlist_size])

        # Create boolean mask
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=self.device)
        for idx in greenlist_ids:
            mask[idx] = True

        return mask

    def get_greenlist_ids(
            self,
            context_tokens: Union[int, List[int]],
            vocab_size: int
    ) -> List[int]:
        """
        Get list of greenlist token IDs.

        Args:
            context_tokens: Previous token ID(s) for seeding
            vocab_size: Size of the vocabulary

        Returns:
            List of token IDs in the greenlist
        """
        mask = self.get_greenlist(context_tokens, vocab_size)
        return torch.where(mask)[0].tolist()

    def is_green_token(
            self,
            token_id: int,
            context_tokens: Union[int, List[int]],
            vocab_size: int
    ) -> bool:
        """
        Check if a token is in the greenlist.

        Args:
            token_id: Token ID to check
            context_tokens: Previous token ID(s) for seeding
            vocab_size: Size of the vocabulary

        Returns:
            True if token is green, False otherwise
        """
        mask = self.get_greenlist(context_tokens, vocab_size)
        return mask[token_id].item()

    def apply_watermark_logits(
            self,
            logits: torch.Tensor,
            context_tokens: Union[int, List[int]]
    ) -> torch.Tensor:
        """
        Apply watermark bias to logits during generation.

        Args:
            logits: Raw logits from model, shape (batch_size, vocab_size) or (vocab_size,)
            context_tokens: Previous token ID(s) for seeding

        Returns:
            Modified logits with watermark bias applied
        """
        # Handle 1D logits
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        vocab_size = logits.shape[-1]
        greenlist_mask = self.get_greenlist(context_tokens, vocab_size)

        # Apply bias to green tokens
        watermarked_logits = logits.clone()
        watermarked_logits[:, greenlist_mask] += self.delta

        if squeeze_output:
            watermarked_logits = watermarked_logits.squeeze(0)

        return watermarked_logits

    def compute_z_score(
            self,
            green_count: int,
            total_count: int
    ) -> float:
        """
        Compute z-score for watermark detection.

        Args:
            green_count: Number of green tokens observed
            total_count: Total number of tokens

        Returns:
            Z-score statistic
        """
        if total_count == 0:
            return 0.0

        # Expected values under null hypothesis
        expected_green = total_count * self.gamma
        std = np.sqrt(total_count * self.gamma * (1 - self.gamma))

        if std == 0:
            return 0.0

        z_score = (green_count - expected_green) / std
        return z_score

    def get_binary_sequence(
            self,
            token_ids: List[int],
            vocab_size: int
    ) -> List[int]:
        """
        Convert token sequence to binary (green/red) sequence.

        Args:
            token_ids: List of token IDs
            vocab_size: Size of the vocabulary

        Returns:
            List of 1s (green) and 0s (red)
        """
        if len(token_ids) < 2:
            return []

        binary_seq = []
        for i in range(1, len(token_ids)):
            context = token_ids[:i]
            is_green = self.is_green_token(token_ids[i], context, vocab_size)
            binary_seq.append(1 if is_green else 0)

        return binary_seq


def get_greenlist(
        context_tokens: Union[int, List[int]],
        vocab_size: int,
        gamma: float = 0.25,
        hash_key: int = 15485863
) -> List[int]:
    """
    Convenience function to get greenlist IDs.

    Args:
        context_tokens: Previous token ID(s)
        vocab_size: Vocabulary size
        gamma: Greenlist proportion
        hash_key: Hash key for reproducibility

    Returns:
        List of greenlist token IDs
    """
    watermark = GreenlistWatermark(gamma=gamma, hash_key=hash_key, device="cpu")
    return watermark.get_greenlist_ids(context_tokens, vocab_size)