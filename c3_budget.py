"""Durable integer microdollar reservations. This module never handles payloads."""

from contextlib import contextmanager
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import re

MICRO = 1_000_000
HARD_CAP = 20_500_000
MAX_PROVIDER_OUTPUT = 2_048


class BudgetStop(RuntimeError):
    pass


class UsageOverrun(BudgetStop):
    """A provider response exceeded its recorded reservation."""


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


def _valid_probe_identity(value):
    return (type(value) in (list, tuple) and len(value) == 2
            and value[0] in ("responses", "chat") and _identifier(value[1]))


def _unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate ledger field")
    return row


class _Accounting:
    """Prefix totals for the common live/replay reservation check."""

    def __init__(self):
        self.active = None
        self.cost = self.retries = 0
        self.models = {}
        self.roles = defaultdict(int)
        self.parse_recoveries = defaultdict(int)
        self.episodes = defaultdict(lambda: [0, 0, 0])
        self.decisions = defaultdict(lambda: [0, 0, 0])

    def record(self, key, row, prior):
        episode, model, decision, _ = key
        self.models[episode] = model
        delta = [row[field] - (prior[field] if prior is not None else 0)
                 for field in ("inputs", "outputs", "cost_micro")]
        for totals in (self.episodes[episode], self.decisions[episode, decision]):
            for index, amount in enumerate(delta):
                totals[index] += amount
        self.cost += delta[2]
        self.roles[episode.rpartition("-")[2]] += delta[2]
        self.retries += prior is None and row["retry"]
        self.parse_recoveries[episode] += prior is None and row.get("parse_recovery", False)
        self.active = key if row["event"] in ("reserve", "uncertain", "overrun") else None


class BudgetLedger:
    def __init__(self, path, *, run_id, prices, ceiling=HARD_CAP, episode_inputs=96_000,
                 episode_outputs=17_664, decision_inputs=16_384, decision_outputs=6_144,
                 retry_limit=0, max_parse_recoveries_per_episode=0, require_existing=False, roles=None,
                 bindings=None):
        if (not _identifier(run_id) or type(ceiling) is not int or not 0 <= ceiling <= HARD_CAP
                or any(not _identifier(name) for name in prices)
                or any(type(n) is not int or n <= 0 for n in
                       (episode_inputs, episode_outputs, decision_inputs, decision_outputs))
                or any(type(n) is not int or n < 0 for n in (retry_limit, max_parse_recoveries_per_episode))):
            raise ValueError("Invalid ledger configuration")
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")
        self.run_id, self.prices, self.ceiling = run_id, dict(prices), ceiling
        self.episode_limits = episode_inputs, episode_outputs
        self.decision_limits = decision_inputs, decision_outputs
        self.retry_limit = retry_limit
        self.max_parse_recoveries_per_episode = max_parse_recoveries_per_episode
        self.header = dict(run_id=run_id, event="limits", ceiling=ceiling,
                           prices={name: [p.input_per_million, p.output_per_million]
                                   for name, p in prices.items()},
                           episode_limits=list(self.episode_limits),
                           decision_limits=list(self.decision_limits), retry_limit=retry_limit)
        if max_parse_recoveries_per_episode:
            self.header["max_parse_recoveries_per_episode"] = max_parse_recoveries_per_episode
        self.roles = {} if roles is None else dict(roles)
        self.bindings = {} if bindings is None else dict(bindings)
        if roles is not None:
            self._bind_roles()
        elif self.bindings:
            raise ValueError("Role bindings require role limits")
        self._open(require_existing)

    def _bind_roles(self):
        if (set(self.roles) != {"robot", "human"}
                or any(not isinstance(cap, RoleLimit) or not cap.valid() for cap in self.roles.values())
                or any(not _identifier(episode) or self._role(episode) not in self.roles
                       or type(binding) is not tuple or len(binding) != 2
                       or binding[0] not in self.prices or not _identifier(binding[1])
                       for episode, binding in self.bindings.items())):
            raise ValueError("Invalid role budget configuration")
        self.header["role_limits"] = {role: cap.document() for role, cap in self.roles.items()}
        self.header["bindings"] = {episode: list(binding) for episode, binding in self.bindings.items()}

    @staticmethod
    def _role(episode):
        return episode.rpartition("-")[2]

    def account(self, episode):
        model, snapshot = self.bindings[episode]
        return RoleAccount(self, episode, model, snapshot)

    def _open(self, require_existing):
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

    def _read(self, *, with_accounting=False, expected_sha256=None):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            raise BudgetStop("Missing budget_ledger.jsonl") from None
        except OSError:
            raise BudgetStop("Cannot read budget_ledger.jsonl") from None
        if not raw:
            raise BudgetStop("Empty budget_ledger.jsonl")
        if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
            raise BudgetStop("Budget ledger digest mismatch")
        try:
            if not raw.endswith(b"\n"):
                raise ValueError
            header, *entries = [json.loads(line, object_pairs_hook=_unique_fields) for line in raw.splitlines()]
            if json.dumps(header, sort_keys=True) != json.dumps(self.header, sort_keys=True):
                raise ValueError
            requests = {}
            accounting = _Accounting()
            for row in entries:
                if (type(row) is not dict or type(row.get("request")) is not list
                        or row.keys() - {"response_sha256", "probe_identity", "parse_recovery"} !=
                        {"request", "inputs", "outputs", "cost_micro", "event", "retry", "run_id"}):
                    raise ValueError
                episode, model, decision, attempt = key = tuple(row["request"])
                inputs, outputs, amount = row["inputs"], row["outputs"], row["cost_micro"]
                event, retry = row["event"], row["retry"]
                parse_recovery = row.get("parse_recovery", False)
                if (row["run_id"] != self.run_id or not _identifier(episode) or model not in self.prices
                        or type(decision) is not int or decision < 0
                        or type(attempt) is not int or not 1 <= attempt <= 3
                        or type(retry) is not bool or type(amount) is not int
                        or ("parse_recovery" in row and parse_recovery is not True)
                        or amount != self.prices[model].cost(inputs, outputs)
                        or ("response_sha256" in row and not re.fullmatch(r"[0-9a-f]{64}", row["response_sha256"]))
                        or ("probe_identity" in row and (event != "confirm" or "response_sha256" not in row
                                                        or not _valid_probe_identity(row["probe_identity"])))):
                    raise ValueError
                if event == "reserve":
                    if not inputs or not outputs or "response_sha256" in row:
                        raise ValueError
                    self._check_reservation(requests, accounting, key, inputs, outputs, amount, retry, parse_recovery)
                    prior = None
                else:
                    prior = requests[key]
                    if (accounting.active != key or prior["event"] != "reserve" or retry != prior["retry"]
                            or parse_recovery != prior.get("parse_recovery", False)):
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
                requests[key] = row
                accounting.record(key, row, prior)
            return (requests, accounting) if with_accounting else requests
        except (ValueError, KeyError, TypeError, RecursionError, BudgetStop):
            raise BudgetStop("Invalid budget_ledger.jsonl or changed budget configuration") from None

    def requests(self, episode=None, *, expected_sha256=None):
        with exclusive(self.lock):
            rows = self._read(expected_sha256=expected_sha256)
            return {k: row for k, row in rows.items() if episode is None or k[0] == episode}

    def totals(self, episode=None, *, before_decision=None):
        rows = [row for key, row in self.requests(episode).items()
                if before_decision is None or key[2] < before_decision]
        return dict(charged_micro=sum(r["cost_micro"] for r in rows
                                      if r["event"] in ("confirm", "overrun", "conservative")),
                    outstanding_micro=sum(r["cost_micro"] for r in rows if r["event"] in ("reserve", "uncertain")),
                    submissions=len(rows), unresolved=sum(r["event"] in ("reserve", "uncertain") for r in rows),
                    overruns=sum(r["event"] == "overrun" for r in rows))

    def reserve(self, episode, model, decision, attempt, inputs, outputs, *, retry=False, parse_recovery=False):
        if (not _identifier(episode) or model not in self.prices
                or type(decision) is not int or decision < 0 or type(attempt) is not int
                or not 1 <= attempt <= 3 or type(inputs) is not int or inputs <= 0
                or type(outputs) is not int or outputs <= 0 or type(retry) is not bool
                or type(parse_recovery) is not bool):
            raise ValueError("Invalid reservation")
        key = episode, model, decision, attempt
        amount = self.prices[model].cost(inputs, outputs)
        with exclusive(self.lock):
            requests, accounting = self._read(with_accounting=True)
            self._check_reservation(requests, accounting, key, inputs, outputs, amount, retry, parse_recovery)
            row = dict(run_id=self.run_id, event="reserve", request=key,
                       inputs=inputs, outputs=outputs, cost_micro=amount, retry=retry)
            if parse_recovery:
                row["parse_recovery"] = True
            self._append(row)
        return key

    def _check_reservation(self, requests, accounting, key, inputs, outputs, amount, retry, parse_recovery):
        episode, model, decision, attempt = key
        if self.roles:
            role = self._role(episode)
            binding = self.bindings.get(episode)
            if binding is None or binding[0] != model:
                raise BudgetStop("Submission differs from role binding")
            cap = self.roles[role]
            if (cap.decisions is not None and decision >= cap.decisions) or (retry and not cap.retries):
                raise BudgetStop("Role decision or retry ceiling reached")
            if accounting.roles[role] + amount > cap.ceiling:
                raise BudgetStop("Role cost ceiling reached")
        if accounting.active is not None:
            raise BudgetStop("Campaign paused with unresolved or over-limit provider usage")
        if key in requests:
            raise BudgetStop("Provider submission already recorded")
        if retry != (attempt > 1) or (retry and (episode, model, decision, attempt - 1) not in requests):
            raise BudgetStop("Invalid provider attempt sequence")
        if retry and accounting.retries >= self.retry_limit:
            raise BudgetStop("Campaign retry allowance exhausted")
        if accounting.models.get(episode, model) != model:
            raise BudgetStop("Episode model mismatch")
        if parse_recovery:
            previous = requests.get((episode, model, decision, attempt - 1), {})
            if (not retry or previous.get("event") != "confirm" or "response_sha256" not in previous
                    or previous.get("parse_recovery")):
                raise BudgetStop("Invalid parse recovery sequence")
            if accounting.parse_recoveries[episode] >= self.max_parse_recoveries_per_episode:
                raise BudgetStop("Episode parse recovery allowance exhausted")
        episode_limits, decision_limits = self._token_limits(episode)
        for totals, limits in ((accounting.episodes[episode], episode_limits),
                               (accounting.decisions[episode, decision], decision_limits)):
            if totals[0] + inputs > limits[0] or totals[1] + outputs > limits[1]:
                raise BudgetStop("Decision or episode token ceiling reached")
            if totals[2] + amount > self.prices[model].cost(*limits):
                raise BudgetStop("Decision or episode cost ceiling reached")
        if accounting.cost + amount > self.ceiling:
            raise BudgetStop("Hard campaign ceiling reached")

    def _token_limits(self, episode):
        if self.roles:
            cap = self.roles[self._role(episode)]
            return cap.episode_tokens, cap.decision_tokens
        return self.episode_limits, self.decision_limits

    def reconcile(self, key, *, usage=None, unbilled=False, worst_case=False, response_digest=None,
                  probe_identity=None):
        if response_digest is not None and not re.fullmatch(r"[0-9a-f]{64}", response_digest):
            raise ValueError("Invalid response digest")
        if probe_identity is not None and (not response_digest or not _valid_probe_identity(probe_identity)):
            raise ValueError("Invalid probe identity")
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
            if probe_identity is not None and row["event"] == "confirm":
                row["probe_identity"] = list(probe_identity)
            self._append(row)
            if row["event"] == "overrun":
                raise UsageOverrun("Provider usage exceeded its reservation")
            return row["event"]


@dataclass(frozen=True)
class RoleLimit:
    ceiling: int
    episode_tokens: tuple[int, int]
    decision_tokens: tuple[int, int]
    decisions: int | None = None
    retries: bool = False

    def valid(self):
        return (type(self.ceiling) is int and 0 <= self.ceiling <= HARD_CAP
                and all(type(pair) is tuple and len(pair) == 2
                        and all(type(n) is int and n > 0 for n in pair)
                        for pair in (self.episode_tokens, self.decision_tokens))
                and (self.decisions is None or type(self.decisions) is int and self.decisions > 0)
                and type(self.retries) is bool)

    def document(self):
        return dict(ceiling=self.ceiling, episode_tokens=list(self.episode_tokens),
                    decision_tokens=list(self.decision_tokens), decisions=self.decisions, retries=self.retries)


class RoleAccount:
    """Write capability for a single bound episode, with no campaign queries."""

    __slots__ = ("__ledger", "__episode", "__model", "__snapshot")

    def __init__(self, ledger, episode, model, snapshot):
        self.__ledger, self.__episode, self.__model = ledger, episode, model
        self.__snapshot = snapshot

    @property
    def snapshot(self):
        return self.__snapshot

    def reserve(self, decision, inputs, outputs):
        self.__ledger.reserve(self.__episode, self.__model, decision, 1, inputs, outputs)

    def reconcile(self, decision, **kwargs):
        return self.__ledger.reconcile((self.__episode, self.__model, decision, 1), **kwargs)

