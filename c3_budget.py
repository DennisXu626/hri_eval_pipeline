"""Durable integer microdollar reservations. This module never handles payloads."""

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re

MICRO = 1_000_000
HARD_CAP = 20_500_000


class BudgetStop(RuntimeError):
    pass


def usd_to_micro(value):
    try:
        amount = Decimal(str(value)) * MICRO
        if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
            raise ValueError
        return int(amount)
    except (InvalidOperation, ValueError):
        raise ValueError("Use a nonnegative USD amount with at most six decimal places") from None


@dataclass(frozen=True)
class Price:
    input_per_million: int
    output_per_million: int

    def cost(self, inputs, outputs):
        if any(type(n) is not int or n < 0 for n in (inputs, outputs, self.input_per_million,
                                                    self.output_per_million)):
            raise ValueError("Invalid token or price count")
        return (inputs*self.input_per_million + outputs*self.output_per_million + MICRO-1)//MICRO


@contextmanager
def exclusive(path):
    """An OS lock is released even if the process dies. Never delete its inode."""
    with Path(path).open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise BudgetStop("Output is locked by another process") from None
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise BudgetStop("Output is locked by another process") from None
        yield


def quote(matrix, prices, input_tokens, output_tokens):
    return sum(prices[item].cost(input_tokens, output_tokens) for item in matrix)


def _identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", value) is not None


class BudgetLedger:
    def __init__(self, path, *, run_id, prices, ceiling=HARD_CAP, episode_inputs=64_000,
                 episode_outputs=8_000, decision_inputs=16_384, decision_outputs=1_024,
                 retry_limit=0, require_existing=False):
        if (not _identifier(run_id) or type(ceiling) is not int or not 0 <= ceiling <= HARD_CAP
                or any(not _identifier(name) for name in prices)
                or any(type(n) is not int or n <= 0 for n in
                       (episode_inputs, episode_outputs, decision_inputs, decision_outputs))
                or type(retry_limit) is not int or retry_limit < 0):
            raise ValueError("Invalid ledger configuration")
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")
        self.run_id, self.prices, self.ceiling = run_id, dict(prices), ceiling
        self.episode_limits = episode_inputs, episode_outputs
        self.decision_limits = decision_inputs, decision_outputs
        self.retry_limit = retry_limit
        self.header = dict(run_id=run_id, event="limits", ceiling=ceiling,
                           prices={name: [p.input_per_million, p.output_per_million]
                                   for name, p in prices.items()},
                           episode_limits=list(self.episode_limits),
                           decision_limits=list(self.decision_limits), retry_limit=retry_limit)
        with exclusive(self.lock):
            if not self.path.exists() and not require_existing:
                self._append(self.header)
            else:
                self._read()

    def _append(self, row):
        with self.path.open("ab") as stream:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _read(self):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            raise BudgetStop("Missing budget_ledger.jsonl") from None
        except OSError:
            raise BudgetStop("Cannot read budget_ledger.jsonl") from None
        if not raw:
            raise BudgetStop("Empty budget_ledger.jsonl")
        try:
            if not raw.endswith(b"\n"):
                raise ValueError
            header, *entries = [json.loads(line) for line in raw.splitlines()]
            if json.dumps(header, sort_keys=True) != json.dumps(self.header, sort_keys=True):
                raise ValueError
            requests = {}
            active = None
            accounted = 0
            for row in entries:
                episode, model, decision, attempt = key = tuple(row["request"])
                inputs, outputs, amount = row["inputs"], row["outputs"], row["cost_micro"]
                event, retry = row["event"], row["retry"]
                if (row["run_id"] != self.run_id or not _identifier(episode) or model not in self.prices
                        or type(decision) is not int or decision < 0
                        or type(attempt) is not int or not 1 <= attempt <= 3
                        or type(retry) is not bool or type(amount) is not int
                        or amount != self.prices[model].cost(inputs, outputs)
                        or ("response_sha256" in row and not re.fullmatch(r"[0-9a-f]{64}", row["response_sha256"]))):
                    raise ValueError
                if event == "reserve":
                    if (active is not None or key in requests or not inputs or not outputs
                            or retry != (attempt > 1)
                            or (retry and (episode, model, decision, attempt - 1) not in requests)
                            or inputs > min(self.episode_limits[0], self.decision_limits[0])
                            or outputs > min(self.episode_limits[1], self.decision_limits[1])
                            or "response_sha256" in row or accounted + amount > self.ceiling):
                        raise ValueError
                    active = key
                    accounted += amount
                else:
                    prior = requests[key]
                    if active != key or prior["event"] != "reserve" or retry != prior["retry"]:
                        raise ValueError
                    if event in ("confirm", "overrun"):
                        if (event == "overrun") != (inputs > prior["inputs"] or outputs > prior["outputs"]):
                            raise ValueError
                    elif event == "unbilled":
                        if inputs or outputs:
                            raise ValueError
                    elif (event not in ("uncertain", "conservative")
                          or (inputs, outputs) != (prior["inputs"], prior["outputs"])):
                        raise ValueError
                    accounted += amount - prior["cost_micro"]
                    if event not in ("uncertain", "overrun"):
                        active = None
                requests[key] = row
            return requests
        except (ValueError, KeyError, TypeError, RecursionError, BudgetStop):
            raise BudgetStop("Invalid budget_ledger.jsonl or changed budget configuration") from None

    def requests(self, episode=None):
        with exclusive(self.lock):
            return {k: row for k, row in self._read().items() if episode is None or k[0] == episode}

    def totals(self, episode=None, *, before_decision=None):
        rows = [row for key, row in self.requests(episode).items()
                if before_decision is None or key[2] < before_decision]
        return dict(charged_micro=sum(r["cost_micro"] for r in rows
                                      if r["event"] in ("confirm", "overrun", "conservative")),
                    outstanding_micro=sum(r["cost_micro"] for r in rows if r["event"] in ("reserve", "uncertain")),
                    submissions=len(rows), unresolved=sum(r["event"] in ("reserve", "uncertain") for r in rows),
                    overruns=sum(r["event"] == "overrun" for r in rows))

    def reserve(self, episode, model, decision, attempt, inputs, outputs, *, retry=False):
        if (not _identifier(episode) or model not in self.prices
                or type(decision) is not int or decision < 0 or type(attempt) is not int
                or not 1 <= attempt <= 3 or type(inputs) is not int or inputs <= 0
                or type(outputs) is not int or outputs <= 0 or type(retry) is not bool):
            raise ValueError("Invalid reservation")
        key = episode, model, decision, attempt
        amount = self.prices[model].cost(inputs, outputs)
        with exclusive(self.lock):
            self._check_reservation(self._read(), key, inputs, outputs, amount, retry)
            self._append(dict(run_id=self.run_id, event="reserve", request=key,
                              inputs=inputs, outputs=outputs, cost_micro=amount, retry=retry))
        return key

    def _check_reservation(self, requests, key, inputs, outputs, amount, retry):
        episode, model, decision, attempt = key
        if any(r["event"] in ("reserve", "uncertain", "overrun") for r in requests.values()):
            raise BudgetStop("Campaign paused with unresolved or over-limit provider usage")
        if key in requests:
            raise BudgetStop("Provider submission already recorded")
        if retry != (attempt > 1) or (retry and (episode, model, decision, attempt - 1) not in requests):
            raise BudgetStop("Invalid provider attempt sequence")
        if retry and sum(r["retry"] for r in requests.values()) >= self.retry_limit:
            raise BudgetStop("Campaign retry allowance exhausted")
        episode_rows = [r for k, r in requests.items() if k[0] == episode]
        if any(r["request"][1] != model for r in episode_rows):
            raise BudgetStop("Episode model mismatch")
        decision_rows = [r for r in episode_rows if r["request"][2] == decision]
        for rows, limits in ((episode_rows, self.episode_limits), (decision_rows, self.decision_limits)):
            if any(sum(r[field] for r in rows) + bound > limit for field, bound, limit in
                   zip(("inputs", "outputs"), (inputs, outputs), limits)):
                raise BudgetStop("Decision or episode token ceiling reached")
            if sum(r["cost_micro"] for r in rows) + amount > self.prices[model].cost(*limits):
                raise BudgetStop("Decision or episode cost ceiling reached")
        if sum(r["cost_micro"] for r in requests.values()) + amount > self.ceiling:
            raise BudgetStop("Hard campaign ceiling reached")

    def reconcile(self, key, *, usage=None, unbilled=False, worst_case=False, response_digest=None):
        if response_digest is not None and not re.fullmatch(r"[0-9a-f]{64}", response_digest):
            raise ValueError("Invalid response digest")
        with exclusive(self.lock):
            prior = self._read().get(tuple(key))
            if not prior or prior["event"] != "reserve":
                raise BudgetStop("No pending reservation")
            row = dict(prior, event="uncertain")
            if worst_case:
                row.update(event="conservative")
            elif unbilled and usage is None:
                row.update(event="unbilled", inputs=0, outputs=0, cost_micro=0)
            elif (isinstance(usage, tuple) and len(usage) == 2
                  and all(type(n) is int and n >= 0 for n in usage)):
                inputs, outputs = usage
                overrun = inputs > prior["inputs"] or outputs > prior["outputs"]
                row.update(event="overrun" if overrun else "confirm", inputs=inputs, outputs=outputs,
                           cost_micro=self.prices[key[1]].cost(inputs, outputs))
            if response_digest:
                row["response_sha256"] = response_digest
            self._append(row)
            if row["event"] == "overrun":
                raise BudgetStop("Provider usage exceeded its reservation")
            return row["event"]

