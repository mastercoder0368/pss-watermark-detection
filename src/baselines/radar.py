"""
RADAR baseline implementation.

RADAR (Robust AI-text Detection via Adversarial leaRning) uses adversarial
training to create a detector that is robust to various text modifications.

Reference: Hu et al. (2023) - "RADAR: Robust AI-Text Detection via
Adversarial Learning"
"""

import logging
from typing import List, Dict, Any, Optional

import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class RADARDetector:
    """
    RADAR AI text detector.

    Uses a RoBERTa-based classifier trained with adversarial learning
    for robust AI text detection.

    Attributes:
        model_name: Name/path of the model
        threshold: Classification threshold

    Example:
        >>> detector = RADARDetector()
        >>> result = detector.detect(text)
        >>> print(f"Is AI: {result['is_ai_generated']}")
    """

    def __init__(
            self,
            model_name: str = "TrustSafeAI/RADAR-Vicuna-7B",
            model_path: Optional[str] = None,
            threshold: float = 0.5,
            device: str = "cuda",
            max_length: int = 512
    ):
        """
        Initialize RADAR detector.

        Args:
            model_name: HuggingFace model ID or local path
            model_path: Path to local model (overrides model_name)
            threshold: Classification threshold
            device: Device to use
            max_length: Maximum sequence length
        """
        self.model_name = model_path or model_name
        self.threshold = threshold
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_length = max_length

        self._model = None
        self._tokenizer = None

        logger.info(f"Initialized RADARDetector: model={self.model_name}")

    @property
    def tokenizer(self):
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )
            except Exception:
                # Fall back to RoBERTa tokenizer
                logger.warning(
                    f"Could not load tokenizer from {self.model_name}, "
                    f"using roberta-base"
                )
                self._tokenizer = AutoTokenizer.from_pretrained("roberta-base")

            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    @property
    def model(self):
        """Lazy load model."""
        if self._model is None:
            try:
                logger.info(f"Loading RADAR model: {self.model_name}")
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    num_labels=2,
                    trust_remote_code=True
                ).to(self.device)
            except Exception as e:
                logger.warning(
                    f"Could not load RADAR model: {e}. "
                    f"Using roberta-base as fallback (results will be baseline)."
                )
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    "roberta-base",
                    num_labels=2
                ).to(self.device)

            self._model.eval()
        return self._model

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Detect AI-generated text using RADAR.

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
        ).to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # Get prediction (class 1 = AI-generated)
        ai_prob = probs[0, 1].item()
        is_ai = ai_prob > self.threshold

        return {
            "is_ai_generated": is_ai,
            "score": ai_prob,
            "confidence": abs(ai_prob - 0.5) * 2,
            "threshold": self.threshold,
            "method": "radar"
        }

    def detect_batch(
            self,
            texts: List[str],
            batch_size: int = 32,
            show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Detect AI text in multiple samples.

        Args:
            texts: List of texts
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar

        Returns:
            List of detection results
        """
        results = []

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="RADAR detection")

        for i in iterator:
            batch_texts = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True
            ).to(self.device)

            # Forward pass
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)

            # Process results
            for j in range(len(batch_texts)):
                ai_prob = probs[j, 1].item()
                results.append({
                    "is_ai_generated": ai_prob > self.threshold,
                    "score": ai_prob,
                    "confidence": abs(ai_prob - 0.5) * 2,
                    "threshold": self.threshold,
                    "method": "radar"
                })

        return results

    def get_embeddings(
            self,
            texts: List[str],
            batch_size: int = 32
    ) -> np.ndarray:
        """
        Get text embeddings from the RADAR model.

        Useful for visualization or clustering analysis.

        Args:
            texts: List of texts
            batch_size: Batch size

        Returns:
            Embedding matrix of shape (n_texts, embedding_dim)
        """
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.base_model(**inputs)
                # Use [CLS] token embedding
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)

        return np.vstack(embeddings)