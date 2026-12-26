"""Tokens and cost of a review, counted the same way for every vendor.

Codex counts cached tokens as part of the input; Claude and ``agy`` do not. Here ``input`` is always
the new input only. Reasoning is part of ``output`` for all three; ``reasoning`` repeats it.
"""

import json
import os

COUNTS = ("input", "cache_read", "cache_write", "output", "reasoning")
# Section 8 of the design: the plan for one review, until there are measured ones.
PLANNED = {"input": 150_000, "cache_read": 1_200_000, "cache_write": 0, "output": 25_000}


def prices():
    with open(os.path.join(os.path.dirname(__file__), "prices.json"), encoding="utf-8") as fh:
        return json.load(fh)


def codex(raw):
    """From a ``usage`` of Codex. A missing count stays None, and is then priced high."""
    whole = raw.get("input_tokens")
    read, write = raw.get("cached_input_tokens"), raw.get("cache_write_input_tokens")
    new = None if whole is None else whole - (read or 0) - (write or 0)
    return {"input": new, "cache_read": read, "cache_write": write,
            "output": raw.get("output_tokens"), "reasoning": raw.get("reasoning_output_tokens")}  # fmt: skip


def claude(raw):
    details = raw.get("cache_creation") or {}
    return {"input": raw.get("input_tokens"), "cache_read": raw.get("cache_read_input_tokens"),
            "cache_write": raw.get("cache_creation_input_tokens"),
            "cache_write_5m": details.get("ephemeral_5m_input_tokens", 0),
            "output": raw.get("output_tokens"),
            "reasoning": (raw.get("output_tokens_details") or {}).get("thinking_tokens")}  # fmt: skip


def agy(raw):
    """Cache writes are not reported, and cost no more than new input until 2027-01-12."""
    return {"input": raw.get("input_tokens"), "cache_read": raw.get("cache_read_tokens"),
            "cache_write": None, "output": raw.get("output_tokens"),
            "reasoning": raw.get("thinking_tokens")}  # fmt: skip


def total(requests):
    """The sum of several requests; None where no request reported a count."""
    found = {}
    for name in {n for r in requests for n in r}:
        known = [r[name] for r in requests if r.get(name) is not None]
        found[name] = sum(known) if known else None
    return found


def cost(model, requests):
    """``(dollars, upper)``. ``upper``: something was not reported, so this is a high estimate."""
    table, dollars, upper = prices()["models"][model], 0.0, False
    for one in requests:
        if one.get("input") is None or one.get("output") is None:
            return None, True
        read, write = one.get("cache_read"), one.get("cache_write")
        # An unreported cache count is inside `input` and so already has the full price.
        upper = upper or read is None or (write or 0) > 0 and "cache_write_5m" not in table
        size = one["input"] + (read or 0) + (write or 0)
        rate = table
        if "long" in table and size > table["long"]["above"]:
            rate = table["long"]
        short = one.get("cache_write_5m") or 0
        dollars += one["input"] * rate["input"] + (read or 0) * rate["cache_read"]
        dollars += ((write or 0) - short) * rate["cache_write"]
        dollars += short * rate.get("cache_write_5m", rate["cache_write"])
        dollars += one["output"] * rate["output"]
    return dollars / 1e6, upper


def planned(model):
    """The planned cost of one review; new input could also be written to the cache."""
    table = prices()["models"][model]
    low = cost(model, [{**PLANNED}])[0]
    # A plan for the whole review, so the price for a single long request does not apply.
    if "long" in table:
        flat = {k: v for k, v in table.items() if k != "long"}
        low = sum(PLANNED[k] * flat[k] for k in PLANNED) / 1e6
    more = max(0.0, table["cache_write"] - table["input"])
    return low, low + PLANNED["input"] * more / 1e6
