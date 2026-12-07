"""Text-only Qwen judgments and restartable, per-candidate verdict storage."""

import json
import os
import sqlite3
from concurrent.futures import as_completed
from fractions import Fraction
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..inputs import APPLICABLE, FIELDS, ContractError, parse_json
from .schema import request_schema
from .verdict import deterministic_zero_reason, field_credits


def judgment_input(pair):
    return {
        "prediction_caption": pair.prediction["caption"],
        "facet": pair.reference["facet"],
        "context_caption": pair.reference["caption"],
    }


def prompt_messages():
    assets = Path(__file__).parent / "prompts"
    messages = [{"role": "system", "content": (assets / "judge.txt").read_text(encoding="utf-8")}]
    examples = json.loads((assets / "examples.json").read_text(encoding="utf-8"))
    for example in examples:
        for role, field in (("user", "input"), ("assistant", "judgment")):
            messages.append(
                {"role": role, "content": json.dumps(example[field], ensure_ascii=False)}
            )
    return messages


class Judge:
    def __init__(self, url, model, max_tokens):
        self.url = url.rstrip("/") + "/chat/completions"
        self.messages = prompt_messages()
        self.settings = {
            "model": model,
            "temperature": 0.0,
            "seed": 42,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        self.headers = {"Content-Type": "application/json"}
        if api_key := os.environ.get("EGOACTION_JUDGE_API_KEY"):
            self.headers["Authorization"] = f"Bearer {api_key}"

    def request(self, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        request = Request(self.url, data=data, headers=self.headers)
        try:
            with urlopen(request, timeout=600) as response:
                return parse_json(response.read().decode())
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:1000]
            raise ContractError(f"Judge HTTP {exc.code}: {detail}") from exc

    def judge(self, pair, user_input):
        caption = pair.prediction["caption"]
        schema = request_schema(pair.reference, caption)
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "egoaction_verdict", "strict": True, "schema": schema},
        }
        prompt = [*self.messages, {"role": "user", "content": user_input}]
        messages = prompt
        for attempt in range(3):
            content = None
            try:
                raw = self.request(
                    {**self.settings, "messages": messages, "response_format": response_format}
                )
                choice = raw["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ContractError(
                        f"incomplete Judge response ({choice.get('finish_reason')})"
                    )
                content = choice["message"]["content"]
                verdict = parse_json(content)
                credits = field_credits(pair.reference, caption, verdict)
                return verdict, credits
            except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                if attempt == 2:
                    raise ContractError(f"Unresolved judgment for {pair.key}: {exc}") from exc
                messages = prompt
                if isinstance(content, str) and content.strip():
                    history = (
                        [{"role": "assistant", "content": content}] if len(content) <= 16000 else []
                    )
                    feedback = (
                        f"The response failed validation: {type(exc).__name__}: {exc}. "
                        "Return complete JSON using the original inputs and exact prediction quotations. "
                        "Absent information is missing; explicit incompatible information is contradiction. "
                        "Binding checks concern action membership, separately from field correctness. "
                        "Use unverifiable only for a genuinely undecidable reference or binding. "
                        "Correct the validation issue without raising scores to satisfy validation."
                    )
                    messages = [*prompt, *history, {"role": "user", "content": feedback}]


def open_store(path, judge):
    if judge is None:
        return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db = sqlite3.connect(path, isolation_level=None)
    try:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS judgments (
                video TEXT, gt TEXT, prediction TEXT, input TEXT, verdict TEXT NOT NULL,
                PRIMARY KEY (video, gt, prediction, input)
            ) WITHOUT ROWID;
        """)
        settings = json.dumps(
            {"endpoint": judge.url, "inference": judge.settings, "messages": judge.messages},
            ensure_ascii=False,
            allow_nan=False,
        )
        db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (settings,))
        if db.execute("SELECT value FROM settings WHERE id=1").fetchone()[0] != settings:
            raise ContractError(
                "Judge settings differ from this run. Choose a new output directory."
            )
    except BaseException:
        db.close()
        raise
    return db


def judge_candidates(pairs, db, pool, judge):
    credits = {}
    pending = {}
    lookup = "SELECT verdict FROM judgments WHERE video=? AND gt=? AND prediction=? AND input=?"
    for pair in pairs:
        caption = pair.prediction.get("caption")
        if deterministic_zero_reason(caption):
            credits[pair.key] = {
                k: Fraction() for k in FIELDS if pair.reference["facet"][k]["status"] in APPLICABLE
            }
            continue
        user_input = json.dumps(judgment_input(pair), ensure_ascii=False, allow_nan=False)
        key = (*pair.key, user_input)
        saved = db.execute(lookup, key).fetchone()
        if saved is not None:
            credits[pair.key] = field_credits(pair.reference, caption, parse_json(saved[0]))
        elif judge is None:
            raise ContractError(f"Missing judgment for {pair.key}. Resume with a Judge endpoint.")
        else:
            pending[pool.submit(judge.judge, pair, user_input)] = (pair, key)
    first_error = None
    for future in as_completed(pending):
        pair, key = pending[future]
        try:
            verdict, values = future.result()
        except ContractError as exc:
            first_error = first_error or exc
            continue
        saved = db.execute(
            "INSERT OR IGNORE INTO judgments VALUES (?, ?, ?, ?, ?)",
            (*key, json.dumps(verdict, ensure_ascii=False)),
        )
        if not saved.rowcount:
            # Another runner completed this pair first. Score the stored judgment.
            stored = db.execute(lookup, key).fetchone()[0]
            values = field_credits(pair.reference, pair.prediction["caption"], parse_json(stored))
        credits[pair.key] = values
    if first_error is not None:
        raise first_error
    return credits
