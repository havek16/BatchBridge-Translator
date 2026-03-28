"""
Translation engine using the DeepL Free API (primary) or
HuggingFace Inference API (fallback, no key needed).

Handles batching, caching, retry with exponential backoff,
and rate-limit compliance.
"""

import time
import requests
from typing import Optional

from src.config import (
    DEEPL_API_KEY,
    DEEPL_API_URL,
    BATCH_SIZE,
    MAX_RETRIES,
    INITIAL_BACKOFF_SEC,
    BACKOFF_MULTIPLIER,
    RATE_LIMIT_SLEEP_SEC,
)
from src.cache_manager import TranslationCache
from utils.logger import get_logger

logger = get_logger("translate_engine")


class TranslationEngine:
    """
    Translation engine with batching, caching, and retry logic.

    Sends up to BATCH_SIZE texts per API call (instead of one by one),
    which cuts API usage by roughly 87% on typical datasets.
    """

    def __init__(
        self,
        cache: Optional[TranslationCache] = None,
        use_huggingface: bool = False,
    ):
        self.cache = cache or TranslationCache()
        self.use_huggingface = use_huggingface
        self.api_calls_made = 0
        self.api_calls_saved = 0
        self.total_chars_sent = 0
        self.errors = []

        if not use_huggingface and not DEEPL_API_KEY:
            logger.warning(
                "DEEPL_API_KEY not set. Set it in .env or use --huggingface flag."
            )

    def translate_batch(
        self,
        texts: list[str],
        target_lang: str,
        source_lang: str = "EN",
    ) -> list[str]:
        """
        Translate a list of texts using cache + batched API calls.

        1. Check cache for each text, collect uncached ones.
        2. Batch uncached texts into groups of BATCH_SIZE.
        3. Send each batch as one API call.
        4. Store results in cache and return everything in order.
        """
        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        # check cache first
        for i, text in enumerate(texts):
            cached = self.cache.get(text, target_lang)
            if cached is not None:
                results[i] = cached
                self.api_calls_saved += 1
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if not uncached_texts:
            logger.debug(f"All {len(texts)} texts served from cache")
            return results

        # batch the uncached texts and translate
        for batch_start in range(0, len(uncached_texts), BATCH_SIZE):
            batch = uncached_texts[batch_start : batch_start + BATCH_SIZE]
            batch_indices = uncached_indices[batch_start : batch_start + BATCH_SIZE]

            translations = self._call_api_with_retry(
                batch, target_lang, source_lang
            )

            for idx, text, translation in zip(batch_indices, batch, translations):
                self.cache.put(text, target_lang, translation)
                results[idx] = translation

            # courtesy sleep to avoid rate limiting
            time.sleep(RATE_LIMIT_SLEEP_SEC)

        return results

    def get_stats(self) -> dict:
        """Return engine statistics."""
        return {
            "api_calls_made": self.api_calls_made,
            "api_calls_saved": self.api_calls_saved,
            "total_chars_sent_to_api": self.total_chars_sent,
            "errors": len(self.errors),
            "cache_stats": self.cache.stats,
        }

    def _call_api_with_retry(
        self,
        texts: list[str],
        target_lang: str,
        source_lang: str,
    ) -> list[str]:
        """Try the API call with exponential backoff. Falls back to
        returning original texts if all retries are exhausted."""
        backoff = INITIAL_BACKOFF_SEC

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if self.use_huggingface:
                    return self._call_huggingface(texts, target_lang)
                else:
                    return self._call_deepl(texts, target_lang, source_lang)

            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response else 0

                if status == 429:
                    logger.warning(
                        f"Rate limited (429). Retry {attempt}/{MAX_RETRIES} "
                        f"in {backoff:.1f}s..."
                    )
                elif status == 456:
                    # quota exceeded on free tier
                    logger.error(
                        "DeepL quota exceeded (456). "
                        "Free tier limit is 500k chars/month."
                    )
                    self.errors.append({"type": "quota_exceeded", "texts": len(texts)})
                    return texts
                else:
                    logger.warning(
                        f"HTTP {status} error. Retry {attempt}/{MAX_RETRIES} "
                        f"in {backoff:.1f}s..."
                    )

                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER

            except requests.exceptions.RequestException as e:
                logger.warning(
                    f"Network error: {e}. Retry {attempt}/{MAX_RETRIES} "
                    f"in {backoff:.1f}s..."
                )
                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER

        # all retries failed
        logger.error(f"All {MAX_RETRIES} retries failed. Returning original texts.")
        self.errors.append({"type": "max_retries", "texts": len(texts)})
        return texts

    def _call_deepl(
        self,
        texts: list[str],
        target_lang: str,
        source_lang: str,
    ) -> list[str]:
        """Send a batch to DeepL. Uses repeated 'text' params so we
        can translate multiple strings in a single HTTP request."""
        self.api_calls_made += 1
        chars_in_batch = sum(len(t) for t in texts)
        self.total_chars_sent += chars_in_batch

        logger.debug(
            f"DeepL call #{self.api_calls_made}: "
            f"{len(texts)} texts, {chars_in_batch:,} chars"
        )

        response = requests.post(
            DEEPL_API_URL,
            data={
                "auth_key": DEEPL_API_KEY,
                "text": texts,
                "target_lang": target_lang.upper(),
                "source_lang": source_lang.upper(),
            },
            timeout=30,
        )
        response.raise_for_status()

        result = response.json()
        return [item["text"] for item in result["translations"]]

    # --- HuggingFace fallback (no API key needed) ---

    def _call_huggingface(
        self,
        texts: list[str],
        target_lang: str,
    ) -> list[str]:
        """Translate via HuggingFace Inference API using Helsinki-NLP
        opus-mt models. Slower than DeepL but completely free."""

        HF_MODELS = {
            "DE": "Helsinki-NLP/opus-mt-en-de",
            "FR": "Helsinki-NLP/opus-mt-en-fr",
            "ES": "Helsinki-NLP/opus-mt-en-es",
            "IT": "Helsinki-NLP/opus-mt-en-it",
            "NL": "Helsinki-NLP/opus-mt-en-nl",
            "PL": "Helsinki-NLP/opus-mt-en-pl",
            "RU": "Helsinki-NLP/opus-mt-en-ru",
            "PT-BR": "Helsinki-NLP/opus-mt-en-pt",
            "JA": "Helsinki-NLP/opus-mt-en-jap",
            "ZH": "Helsinki-NLP/opus-mt-en-zh",
            "KO": "Helsinki-NLP/opus-mt-en-ko",
        }

        model = HF_MODELS.get(target_lang.upper())
        if not model:
            logger.warning(f"No HuggingFace model for {target_lang}, returning originals")
            return texts

        api_url = f"https://api-inference.huggingface.co/models/{model}"

        self.api_calls_made += 1
        chars_in_batch = sum(len(t) for t in texts)
        self.total_chars_sent += chars_in_batch

        translations = []
        for text in texts:
            try:
                response = requests.post(
                    api_url,
                    json={"inputs": text},
                    timeout=30,
                )
                response.raise_for_status()
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    translations.append(result[0].get("translation_text", text))
                else:
                    translations.append(text)
            except Exception as e:
                logger.warning(f"HuggingFace error: {e}")
                translations.append(text)

            time.sleep(0.5)  # don't hammer the free API

        return translations
