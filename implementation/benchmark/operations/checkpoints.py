"""Identify compatible control checkpoints without rewriting saved predictions."""

import hashlib
import json

LEGACY_NAMESPACE = "revision_500_controls_v1"


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def bind(db, plan, reused, protocol, key_function, deployments, *, persist=True):
    """Validate the active inputs and resolve IDs from pre-versioned checkpoints."""
    digest = fingerprint([protocol, deployments, sorted(
        (panel, model, method, key, fingerprint(task))
        for panel, model, method, key, task in plan
    )])
    ids = {row[0] for row in db.execute("SELECT id FROM results UNION SELECT id FROM failures")}
    current = {row[3] for row in plan}
    db.execute("CREATE TABLE IF NOT EXISTS control_protocol (id INTEGER PRIMARY KEY, digest TEXT, namespace TEXT)")
    saved = db.execute("SELECT digest, namespace FROM control_protocol WHERE id=1").fetchone()
    if saved:
        if saved[0] != digest or saved[1] not in (protocol, LEGACY_NAMESPACE):
            raise ValueError("Panel, protocol or deployment changed. Use a separate output directory.")
        namespace = saved[1]
    else:
        namespace = LEGACY_NAMESPACE if ids - current else protocol
    if namespace == LEGACY_NAMESPACE:
        aliases = {key: key_function(model, method, task, namespace=namespace)
                   for _, model, method, key, task in plan}
        if len(set(aliases.values())) != len(aliases):
            raise ValueError("Ambiguous legacy checkpoint keys.")
        plan = [(p, m, method, aliases[key], t) for p, m, method, key, t in plan]
        reused = {aliases[key]: value for key, value in reused.items()}
        current = set(aliases.values())
    if ids - current:
        raise ValueError("Checkpoint contains unknown or mixed request IDs.")
    if not saved and persist:
        with db:
            db.execute("INSERT INTO control_protocol VALUES (1, ?, ?)", (digest, namespace))
    return plan, reused
