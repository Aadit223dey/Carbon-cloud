from __future__ import annotations

import re
from pathlib import Path
import numpy as np


class TinyNeuralRouter:
    """
    Drift-Resistant 2-Layer Neural Network (MLP) in pure NumPy (< 2 MB RAM).
    Uses whole-word regex boundaries (so 'api' never matches 'capital'), balanced anchor
    replay, bias clamping, versioned weights, and multi-probe sanity-check auto-reset.
    """

    ROUTER_VERSION = 5
    INPUT_DIM = 64
    HIDDEN_DIM = 24
    LEARNING_RATE = 0.025
    ONLINE_LEARNING_RATE = 0.01

    HARD_TOKENS = (
        "python", "script", "debug", "refactor", "algorithm",
        "architect", "reusable skill", "scrape", "prove",
        "derive", "calculus", "equation", "optimize",
        "sql", "api", "html", "javascript", "circuit", "neural", "csv",
        "unit test", "multi-file", "kubernetes", "docker", "regex",
    )
    SIMPLE_TOKENS = (
        "hello", "hi", "hey", "thanks", "thank", "time", "date", "open",
        "remind", "reminder", "youtube", "notepad", "calculator", "folder",
        "delete", "list", "show", "tasks", "schedules", "who", "bye", "play",
        "pause", "mute", "volume", "scroll", "close", "launch", "rename",
        "capital", "meaning", "define", "weather", "what", "where", "when",
        "why", "how", "explain", "summarize", "translate", "tell", "give",
        "difference", "between", "facts", "recipe", "joke", "poem", "story",
        "country", "city", "history", "convert", "spell", "please", "could",
        "can", "zip", "postal", "area", "stand", "compare",
    )

    SIMPLE_QUESTION_PREFIXES = (
        "what is ", "what's ", "whats ", "who is ", "who was ", "where is ",
        "when is ", "when was ", "why is ", "why do ", "how does ", "how do ",
        "how many ", "how much ", "can you tell me", "could you tell me",
        "could you please tell me", "tell me ", "explain ", "define ",
        "meaning of ", "translate ", "summarize ",
    )

    ANCHOR_SEEDS = (
        ("hello who are you", 0.0),
        ("hi carbon how are you", 0.0),
        ("what time is it right now", 0.0),
        ("what is the capital of japan", 0.0),
        ("could you please tell me what the capital of japan is", 0.0),
        ("what is the zip code of tokyo japan", 0.0),
        ("what does api stand for in simple terms", 0.0),
        ("explain how photosynthesis works in simple words for a student", 0.0),
        ("explain how gravity works", 0.0),
        ("who won the fifa world cup in 2022 and where was it held", 0.0),
        ("tell me three interesting facts about octopuses and dolphins", 0.0),
        ("translate good morning how are you into french and spanish", 0.0),
        ("summarize this article in three short bullet points", 0.0),
        ("what is the difference between ram and rom in a computer", 0.0),
        ("compare apples and oranges in taste and nutrition", 0.0),
        ("give me a quick recipe for pasta with garlic and olive oil", 0.0),
        ("how many continents are there in the world", 0.0),
        ("open youtube", 0.0),
        ("open youtube every day at 9 pm", 0.0),
        ("remind me to study at 4 pm", 0.0),
        ("create a folder on my desktop called notes", 0.0),
        ("launch notepad and calculator", 0.0),
        ("show my pending tasks", 0.0),
        ("mute volume", 0.0),
        ("shut down my laptop", 0.0),
        ("can you change your voice to thomas neutral", 0.0),
        ("write a python script to sort a list", 1.0),
        ("debug my code", 1.0),
        ("write a python script to parse csv and save it as a reusable skill", 1.0),
        ("debug my algorithm and optimize time complexity step by step", 1.0),
        ("research latest robotics specs and build a comparison table in python", 1.0),
        ("solve this calculus derivative equation and prove the result", 1.0),
        ("architect a full web scraper and export structured json report", 1.0),
        ("build an automated portfolio analyzer in python with charts", 1.0),
        ("refactor this backend api module and write unit tests", 1.0),
        ("write a sql query to join orders and customers and aggregate revenue", 1.0),
        ("build a multi-file dashboard with authentication and charts", 1.0),
        ("scrape product prices from this site and export a csv report", 1.0),
    )

    CALIBRATION_PROBES = (
        ("what is the capital of japan", 0.0),
        ("hello how are you", 0.0),
        ("explain how gravity works in simple words", 0.0),
        ("could you please tell me what the capital of japan is", 0.0),
        ("write a python script to parse csv and save it as a reusable skill", 1.0),
        ("debug my algorithm and optimize time complexity step by step", 1.0),
    )

    def __init__(self, weights_path: Path) -> None:
        self.weights_path = weights_path
        self.train_steps = 0
        self.last_loss = 0.0
        self._replay_idx = 0
        self._easy_anchors = [pair for pair in self.ANCHOR_SEEDS if pair[1] < 0.5]
        self._hard_anchors = [pair for pair in self.ANCHOR_SEEDS if pair[1] >= 0.5]
        self._load_or_init()

    def _passes_calibration(self) -> bool:
        for text, target in self.CALIBRATION_PROBES:
            prob = self.predict_hard_probability(text)
            if target < 0.5 and prob >= 0.35:
                return False
            if target >= 0.5 and prob < 0.55:
                return False
        return True

    def _load_or_init(self) -> None:
        if self.weights_path.exists():
            try:
                data = np.load(str(self.weights_path))
                version = int(data["router_version"]) if "router_version" in data else 0
                if version == self.ROUTER_VERSION:
                    self.w1 = data["w1"].astype(np.float32)
                    self.b1 = data["b1"].astype(np.float32)
                    self.w2 = data["w2"].astype(np.float32)
                    self.b2 = data["b2"].astype(np.float32)
                    self.train_steps = int(data["train_steps"])
                    self.last_loss = float(data["last_loss"])
                    if self._passes_calibration():
                        return
            except Exception:
                pass

        rng = np.random.default_rng(42)
        self.w1 = (rng.standard_normal((self.INPUT_DIM, self.HIDDEN_DIM)) * np.sqrt(2.0 / self.INPUT_DIM)).astype(np.float32)
        self.b1 = np.zeros((1, self.HIDDEN_DIM), dtype=np.float32)
        self.w2 = (rng.standard_normal((self.HIDDEN_DIM, 1)) * np.sqrt(1.0 / self.HIDDEN_DIM)).astype(np.float32)
        self.b2 = np.zeros((1, 1), dtype=np.float32)
        self.train_steps = 0
        self.last_loss = 0.0
        self._bootstrap_priors()

    def _bootstrap_priors(self) -> None:
        for _ in range(70):
            for text, label in self.ANCHOR_SEEDS:
                self._single_grad_step(text, label, lr=self.LEARNING_RATE)
        self.save()

    @classmethod
    def featurize(cls, text: str) -> np.ndarray:
        vec = np.zeros((1, cls.INPUT_DIM), dtype=np.float32)
        low = text.lower().strip()
        words = [w.strip(".,!?;:\"'()[]{}") for w in low.split() if w.strip()]

        is_simple_question = any(low.startswith(p) or p in low for p in cls.SIMPLE_QUESTION_PREFIXES)
        has_code_syntax = "```" in low or "def " in low or "import " in low or "select " in low

        # Ignore benign non-coding phrases like 'zip code', 'postal code', 'area code'
        scrubbed = re.sub(
            r"\b(?:zip|postal|area|pin|qr|bar|morse|dress|cheat|color|country|promo|coupon|access|verification)\s+code\b",
            "",
            low,
        )
        hard_hits = sum(1 for kw in cls.HARD_TOKENS if re.search(r"\b" + re.escape(kw) + r"\b", scrubbed))
        simple_hits = sum(1 for kw in cls.SIMPLE_TOKENS if re.search(r"\b" + re.escape(kw) + r"\b", low))

        vec[0, 0] = min(len(low) / 400.0, 1.5)
        vec[0, 1] = min(len(words) / 50.0, 1.5)
        vec[0, 2] = 1.5 if has_code_syntax else 0.0
        vec[0, 3] = min(hard_hits / 1.5, 2.5)
        vec[0, 4] = min(simple_hits / 1.5, 2.5)
        vec[0, 5] = 1.2 if ("?" in low or is_simple_question) else 0.0
        vec[0, 6] = 1.0 if any(ch.isdigit() for ch in low) else 0.0
        vec[0, 7] = min(low.count("\n") / 4.0, 2.0)

        for w in words:
            h = 0
            for ch in w:
                h = (h * 31 + ord(ch)) % 56
            vec[0, 8 + h] += 0.6

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def predict_hard_probability(self, text: str) -> float:
        x = self.featurize(text)
        a1 = np.maximum(0.0, x @ self.w1 + self.b1)
        prob = float(self._sigmoid(a1 @ self.w2 + self.b2)[0, 0])
        return round(prob, 4)

    def _single_grad_step(self, text: str, target_hard: float, lr: float | None = None) -> float:
        x = self.featurize(text)
        y = np.array([[float(target_hard)]], dtype=np.float32)

        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.w2 + self.b2
        y_hat = self._sigmoid(z2)

        eps = 1e-6
        loss = float(-(y * np.log(y_hat + eps) + (1.0 - y) * np.log(1.0 - y_hat + eps))[0, 0])

        dz2 = y_hat - y
        dw2 = a1.T @ dz2
        db2 = dz2
        da1 = dz2 @ self.w2.T
        dz1 = da1 * (z1 > 0.0).astype(np.float32)
        dw1 = x.T @ dz1
        db1 = dz1

        step_lr = self.LEARNING_RATE if lr is None else lr
        self.w2 -= step_lr * (dw2 + 5e-4 * self.w2)
        self.b2 = np.clip(self.b2 - step_lr * db2, -1.5, 1.5)
        self.w1 -= step_lr * (dw1 + 5e-4 * self.w1)
        self.b1 = np.clip(self.b1 - step_lr * db1, -1.5, 1.5)

        self.train_steps += 1
        self.last_loss = round(loss, 5)
        return self.last_loss

    def train_step(self, text: str, target_hard: float, save: bool = True) -> float:
        loss = self._single_grad_step(text, target_hard, lr=self.ONLINE_LEARNING_RATE)
        # Balanced anchor replay (2 easy + 2 hard) prevents drift toward HARD mode.
        for offset in range(2):
            idx = (self._replay_idx + offset)
            e_text, e_label = self._easy_anchors[idx % len(self._easy_anchors)]
            h_text, h_label = self._hard_anchors[idx % len(self._hard_anchors)]
            self._single_grad_step(e_text, e_label, lr=self.ONLINE_LEARNING_RATE)
            self._single_grad_step(h_text, h_label, lr=self.ONLINE_LEARNING_RATE)
        self._replay_idx += 2

        if not self._passes_calibration():
            for p_text, p_label in self.CALIBRATION_PROBES:
                self._single_grad_step(p_text, p_label, lr=self.LEARNING_RATE)

        if save:
            self.save()
        return loss

    def save(self) -> None:
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(self.weights_path),
            router_version=np.array(self.ROUTER_VERSION, dtype=np.int64),
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            train_steps=np.array(self.train_steps, dtype=np.int64),
            last_loss=np.array(self.last_loss, dtype=np.float32),
        )

    def stats(self) -> dict[str, float | int | str]:
        return {
            "architecture": f"MLP {self.INPUT_DIM} -> {self.HIDDEN_DIM} (ReLU) -> 1 (Sigmoid)",
            "parameters": int(self.w1.size + self.b1.size + self.w2.size + self.b2.size),
            "train_steps": self.train_steps,
            "last_loss": self.last_loss,
        }
