"""Thin Mistral API wrapper with SQLite caching, retries, and token tracking."""
import hashlib
import json
import os
import random
import sqlite3
import threading
import time

from dotenv import load_dotenv
from mistralai.client import Mistral
import numpy as np

DEFAULT_MODEL = "mistral-small-latest"
DEFAULT_EMBED_MODEL = "mistral-embed"


class LLMError(RuntimeError):
    pass


def is_retryable_error(error):
    status_code = getattr(error, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True

    message = str(error).lower()
    retry_keywords = ("429", "rate limit", "timeout", "timed out", "500", "502", "503", "504", "connection")
    return any(keyword in message for keyword in retry_keywords)


class LLMClient:
    def __init__(self, cache_path="cache/llm.sqlite", api_key=None, default_model=DEFAULT_MODEL):
        load_dotenv()

        self.api_key = api_key or os.environ.get("MISTRAL_API_KEY")
        self.default_model = default_model
        self.client = Mistral(api_key=self.api_key)

        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        self.conn = sqlite3.connect(cache_path, check_same_thread=False)
        self._lock = threading.Lock()

        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_cache (
                    key TEXT PRIMARY KEY,
                    content TEXT,
                    model TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embed_cache (
                    key TEXT PRIMARY KEY,
                    vector_json TEXT,
                    dim INTEGER
                )
                """
            )
            self.conn.commit()

        self.live_calls = 0
        self.cached_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def usage_summary(self):
        with self._lock:
            return {
                "live_calls": self.live_calls,
                "cached_calls": self.cached_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            }

    def close(self):
        with self._lock:
            self.conn.close()

    def _call_with_retries(self, request_fn, max_retries=6):
        last_error = None

        for attempt in range(max_retries):
            try:
                return request_fn()
            except Exception as error:
                last_error = error
                if not is_retryable_error(error) or attempt == max_retries - 1:
                    break
                wait_seconds = (2 ** attempt) + random.uniform(0, 0.5)
                time.sleep(wait_seconds)

        raise LLMError(f"Mistral API call failed: {last_error}") from last_error

    def chat(self, prompt_or_messages, *, model=None, temperature=0.0, max_tokens=None, seed=42):
        model_name = model or self.default_model

        if isinstance(prompt_or_messages, str):
            messages = [{"role": "user", "content": prompt_or_messages}]
        else:
            messages = []

            for message in prompt_or_messages:
                messages.append({"role": message["role"], "content": message["content"]})

        cache_payload = json.dumps(
            {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
            },
            sort_keys=True,
        )
        cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

        with self._lock:
            row = self.conn.execute(
                "SELECT content FROM chat_cache WHERE key = ?",
                (cache_key,),
            ).fetchone()
            if row is not None:
                self.cached_calls += 1
                return row[0]

        response = self._call_with_retries(
            lambda: self.client.chat.complete(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                random_seed=seed,
            )
        )

        content = response.choices[0].message.content
        if content is None:
            content = ""

        elif not isinstance(content, str):
            content = "".join(getattr(chunk, "text", "") for chunk in content)

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO chat_cache (key, content, model, prompt_tokens, completion_tokens)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cache_key, content, model_name, prompt_tokens, completion_tokens),
            )
            self.conn.commit()
            self.live_calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens

        return content

    def embed(self, texts, *, model=DEFAULT_EMBED_MODEL):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        keys = []
        vectors_by_key = {}
        missing_items = []
        seen_missing = set()

        for text in texts:
            cache_payload = json.dumps({"model": model, "text": text}, sort_keys=True)
            cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
            keys.append(cache_key)

            if cache_key in vectors_by_key or cache_key in seen_missing:
                continue

            with self._lock:
                row = self.conn.execute(
                    "SELECT vector_json FROM embed_cache WHERE key = ?",
                    (cache_key,),
                ).fetchone()

            if row is not None:
                vectors_by_key[cache_key] = np.array(json.loads(row[0]), dtype=np.float32)
                with self._lock:
                    self.cached_calls += 1
            else:
                seen_missing.add(cache_key)
                missing_items.append((cache_key, text))

        batches = []
        current_batch = []
        current_tokens = 0

        for cache_key, text in missing_items:
            est_tokens = len(text) // 3 + 1
            if current_batch and (len(current_batch) >= 32 or current_tokens + est_tokens > 6000):
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.append((cache_key, text))
            current_tokens += est_tokens

        if current_batch:
            batches.append(current_batch)

        for batch in batches:
            batch_texts = [text for _, text in batch]
            response = self._call_with_retries(
                lambda batch_texts=batch_texts: self.client.embeddings.create(
                    model=model,
                    inputs=batch_texts,
                )
            )

            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0

            with self._lock:
                for (cache_key, _), item in zip(batch, response.data):
                    vector = np.asarray(item.embedding, dtype=np.float32)
                    vectors_by_key[cache_key] = vector
                    self.conn.execute(
                        """
                        INSERT OR REPLACE INTO embed_cache (key, vector_json, dim)
                        VALUES (?, ?, ?)
                        """,
                        (cache_key, json.dumps(vector.tolist()), int(vector.shape[0])),
                    )
                self.conn.commit()
                self.live_calls += 1
                self.prompt_tokens += prompt_tokens

        return np.vstack([vectors_by_key[cache_key] for cache_key in keys]).astype(np.float32)
