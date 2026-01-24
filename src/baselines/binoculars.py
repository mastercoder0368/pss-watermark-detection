"""
Binoculars baseline implementation.

Binoculars detects AI-generated text by comparing perplexity scores from
two LLMs: an "observer" model and a "performer" model. The key insight is
that AI-generated text has lower perplexity variance between models.

Reference: Hans et al. (2024) - "Spotting LLMs With Binoculars"
"""

import logging
from typing import List, Dict, Any, Optional

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class BinocularsDetector:
    """
    Binoculars AI text detector.

    Uses perplexity comparison between observer and performer models
    to detect AI-generated text.

    Attributes:
        observer_name: Name of the observer model
        performer_name: Name of the performer model
        threshold: Detection threshold

    Example:
        >>> detector = BinocularsDetector()
        >>> result = detector.detect(text)
        >>> print(f"Is AI: {result['is_ai_generated']}")
    """

    def __init__(
            self,
            observer_name: str = "tiiuae/falcon-7b",
            performer_name: str = "tiiuae/falcon-7b-instruct",
            threshold: float = 0.9,
            device: str = "cuda",
            max_length: int = 512
    ):
        """
        Initialize Binoculars detector.

        Args:
            observer_name: HuggingFace model ID for observer
            performer_name: HuggingFace model ID for performer
            threshold: Detection threshold (higher = more likely AI)
            device: Device to use
            max_length: Maximum sequence length
        """
        self.observer_name = observer_name
        self.performer_name = performer_name
        self.threshold = threshold
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_length = max_length

        self._observer_model = None
        self._performer_model = None
        self._tokenizer = None

        logger.info(
            f"Initialized BinocularsDetector: observer={observer_name}, "
            f"performer={performer_name}"
        )

    @property
    def tokenizer(self):
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.observer_name,
                trust_remote_code=True
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    @property
    def observer_model(self):
        """Lazy load observer model."""
        if self._observer_model is None:
            logger.info(f"Loading observer model: {self.observer_name}")
            self._observer_model = AutoModelForCausalLM.from_pretrained(
                self.observer_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            self._observer_model.eval()
        return self._observer_model

    @property
    def performer_model(self):
        """Lazy load performer model."""
        if self._performer_model is None:
            logger.info(f"Loading performer model: {self.performer_name}")
            self._performer_model = AutoModelForCausalLM.from_pretrained(
                self.performer_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            self._performer_model.eval()
        return self._performer_model

    def _compute_perplexity(
            self,
            model,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor
    ) -> float:
        """
        Compute perplexity for a model on given input.

        Args:
            model: The language model
            input_ids: Token IDs
            attention_mask: Attention mask

        Returns:
            Perplexity score
        """
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )
            loss = outputs.loss
            perplexity = torch.exp(loss).item()

        return perplexity

    def _compute_cross_perplexity(
            self,
            observer_model,
            performer_model,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor
    ) -> float:
        """
        Compute cross-perplexity score (Binoculars metric).

        Args:
            observer_model: Observer model
            performer_model: Performer model
            input_ids: Token IDs
            attention_mask: Attention mask

        Returns:
            Binoculars score
        """
        with torch.no_grad():
            # Get observer logits
            observer_outputs = observer_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            observer_logits = observer_outputs.logits

            # Get performer logits
            performer_outputs = performer_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            performer_logits = performer_outputs.logits

            # Compute log probability difference
            observer_log_probs = torch.log_softmax(observer_logits, dim=-1)
            performer_log_probs = torch.log_softmax(performer_logits, dim=-1)

            # Get log probs for actual tokens (shifted by 1)
            shift_labels = input_ids[..., 1:].contiguous()
            shift_observer = observer_log_probs[..., :-1, :].contiguous()
            shift_performer = performer_log_probs[..., :-1, :].contiguous()

            # Gather log probs for actual tokens
            observer_token_probs = torch.gather(
                shift_observer, -1, shift_labels.unsqueeze(-1)
            ).squeeze(-1)
            performer_token_probs = torch.gather(
                shift_performer, -1, shift_labels.unsqueeze(-1)
            ).squeeze(-1)

            # Compute ratio
            ratio = (performer_token_probs - observer_token_probs).mean().item()

            # Convert to score (higher = more likely AI)
            score = 1 / (1 + np.exp(-ratio))

        return score

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Detect AI-generated text using Binoculars.

        Args:
            text: Input text

        Returns:
            Detection result dict
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True
        )

        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        # Compute Binoculars score
        score = self._compute_cross_perplexity(
            self.observer_model,
            self.performer_model,
            input_ids,
            attention_mask
        )

        is_ai = score > self.threshold

        return {
            "is_ai_generated": is_ai,
            "score": score,
            "threshold": self.threshold,
            "method": "binoculars"
        }

    def detect_batch(
            self,
            texts: List[str],
            batch_size: int = 8,
            show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Detect AI text in multiple samples.

        Args:
            texts: List of texts
            batch_size: Batch size
            show_progress: Whether to show progress bar

        Returns:
            List of detection results
        """
        results = []

        iterator = texts
        if show_progress:
            iterator = tqdm(texts, desc="Binoculars detection")

        # Process one at a time (batch processing is complex for this method)
        for text in iterator:
            result = self.detect(text)
            results.append(result)

        return results