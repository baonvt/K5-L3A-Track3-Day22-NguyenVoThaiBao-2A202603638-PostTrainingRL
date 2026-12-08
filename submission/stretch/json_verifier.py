"""S3: strict JSON contract with one integer net_quantity field."""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Accept exactly {net_quantity: integer}; reject booleans, duplicates and extra keys.

    The expected answer follows canonical ASCII C0. Parsing accepts JSON whitespace,
    but a completion must contain exactly one JSON document and must not be truncated.
    """
    from rlvr.verifiers import verify_integer

    if (not isinstance(text, str) or type(truncated) is not bool or truncated or
            verify_integer(answer, answer) != 1.0):
        return 0.0
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        return 0.0
    if (type(obj) is not dict or set(obj) != {"net_quantity"} or
            type(obj["net_quantity"]) is not int):
        return 0.0
    return float(str(obj["net_quantity"]) == answer)
