"""Persistent actions for tea-cart power borrowing.

The service keeps one immutable kitchen description (furnaces, sockets, pots,
arrival cases), an append-only dispatch-record ledger, and a lending-note
register.  Notes are handed to tea stalls before dispatch; later record
corrections therefore never rewrite a collected note.  Reading a note by its
number always returns the snapshot (socket, recall agreement, two losses)
that was signed at issue time, even after a correction.
"""
import json
from itertools import product

from ..codec import encode, payload_hash
from ..errors import ServiceError
from . import inventory as inputs
from . import tea_borrow as rules

# A note registry must stay small enough for the documented readback SLA.
MAX_NOTES = 256
MAX_RECORDS = 64
MAX_CAPS = 32


def configure(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS tea_kitchen_context (
            context_id TEXT PRIMARY KEY, digest TEXT NOT NULL,
            normalized TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS tea_dispatch_records (
            context_id TEXT NOT NULL REFERENCES tea_kitchen_context(context_id),
            sequence INTEGER NOT NULL, record TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(context_id, sequence)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS tea_notes (
            note_no TEXT PRIMARY KEY, context_id TEXT NOT NULL,
            socket_id TEXT NOT NULL, mode TEXT NOT NULL,
            record_sequence INTEGER NOT NULL, snapshot TEXT NOT NULL,
            issued_at INTEGER NOT NULL, digest TEXT NOT NULL,
            UNIQUE(context_id, socket_id)
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS tea_note_lookup ON tea_notes(context_id, note_no)
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS tea_note_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            context_id TEXT NOT NULL, note_no TEXT NOT NULL,
            kind TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS tea_note_event_lookup ON tea_note_events(context_id, note_no, event_id)
    """)


# ---------------------------------------------------------------------------
# Context and dispatch records
# ---------------------------------------------------------------------------

def register_context(db, data):
    inputs.fields(data, ("context_id", "kitchen"))
    context_id = inputs.token(data["context_id"], "context_id")
    normalized = rules.normalize_context(data["kitchen"])
    digest = payload_hash(normalized)
    existing = db.execute("SELECT digest FROM tea_kitchen_context WHERE context_id=?",
                          (context_id,)).fetchone()
    if existing:
        if existing["digest"] != digest:
            raise ServiceError(409, "context_conflict",
                               "Context identifier already names a different kitchen")
        return {"context_id": context_id, "digest": digest, "created": False}
    db.execute("INSERT INTO tea_kitchen_context VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
               (context_id, digest, encode(normalized)))
    return {"context_id": context_id, "digest": digest, "created": True}


def _load_context(db, context_id):
    row = db.execute("SELECT normalized FROM tea_kitchen_context WHERE context_id=?",
                     (context_id,)).fetchone()
    if row is None:
        raise ServiceError(404, "context_unknown", "Register the kitchen description first")
    return json.loads(row["normalized"])


def latest_record_sequence(db, context_id):
    row = db.execute("SELECT MAX(sequence) AS seq FROM tea_dispatch_records WHERE context_id=?",
                     (context_id,)).fetchone()
    return row["seq"]


def _load_record(db, context_id, sequence=None):
    if sequence is None:
        sequence = latest_record_sequence(db, context_id)
    if sequence is None:
        return None, None
    row = db.execute("""
        SELECT record, digest FROM tea_dispatch_records WHERE context_id=? AND sequence=?
    """, (context_id, sequence)).fetchone()
    if row is None:
        raise ServiceError(404, "record_unknown", "No dispatch record with this sequence")
    return json.loads(row["record"]), row["digest"]


def submit_record(db, data):
    """Append a dispatch record. Inconsistent records are refused, never stored."""
    inputs.fields(data, ("context_id", "record"), ("expected_sequence",))
    context_id = inputs.token(data["context_id"], "context_id")
    context = _load_context(db, context_id)
    current = latest_record_sequence(db, context_id)
    expected = data.get("expected_sequence")
    if expected is not None:
        expected = inputs.number(expected, "expected_sequence", 0, MAX_RECORDS)
        if expected != (current or 0):
            raise ServiceError(409, "record_moved", "Dispatch record sequence moved since review")
    try:
        normalized = rules.normalize_record(data["record"], context["cases"])
    except ValueError as exc:
        raise ServiceError(422, "record_inconsistent", str(exc)) from exc
    sequence = (current or 0) + 1
    if sequence > MAX_RECORDS:
        raise ServiceError(409, "register_full", "Too many dispatch record corrections")
    digest = payload_hash(normalized)
    db.execute("INSERT INTO tea_dispatch_records VALUES (?, ?, ?, ?)",
               (context_id, sequence, encode(normalized), digest))
    return {"context_id": context_id, "sequence": sequence, "digest": digest}


def analyze(db, data):
    """Offline full worst-average analysis against the latest (or a given) record."""
    inputs.fields(data, ("context_id",), ("record_sequence", "caps"))
    context_id = inputs.token(data["context_id"], "context_id")
    context = _load_context(db, context_id)
    sequence = data.get("record_sequence")
    if sequence is not None:
        sequence = inputs.number(sequence, "record_sequence", 1, MAX_RECORDS)
    record, _ = _load_record(db, context_id, sequence)
    if record is None:
        raise ServiceError(409, "record_missing", "Submit a dispatch record before analysis")
    caps = data.get("caps", ())
    if not isinstance(caps, list) or not 1 <= len(caps) <= MAX_CAPS:
        raise ValueError(f"caps must list 1–{MAX_CAPS} spilled-tea limits")
    result = rules.choose_contract(context, record, caps)
    result["context_id"] = context_id
    result["record_sequence"] = latest_record_sequence(db, context_id) if sequence is None else sequence
    result["load_ticket"] = rules.load_ticket(context)
    return result


# ---------------------------------------------------------------------------
# Note issuance, correction and readback
# ---------------------------------------------------------------------------

def _issued_sockets(db, context_id):
    rows = db.execute("SELECT socket_id, mode, note_no FROM tea_notes WHERE context_id=?",
                      (context_id,)).fetchall()
    return {row["socket_id"]: {"mode": row["mode"], "note_no": row["note_no"]} for row in rows}


def _remaining_analysis(context, record, fixed_sockets):
    """Worst-average contract analysis over sockets without a collected note."""
    fixed = dict(fixed_sockets)
    free_sockets = [socket["id"] for socket in context["sockets"] if socket["id"] not in fixed]
    socket_ids = [socket["id"] for socket in sorted(context["sockets"], key=lambda item: item["id"])]
    arrangements = list(rules.enumerate_arrangements(context["cases"], record))
    if not arrangements:
        raise ServiceError(422, "record_inconsistent",
                           "Dispatch record is inconsistent: no shift arrangement can satisfy it")
    total = record["total_shifts"]
    reports = []
    for choices in product(rules.POLICIES, repeat=len(free_sockets)):
        policy = dict(fixed)
        policy.update(dict(zip(sorted(free_sockets), choices)))
        assert set(policy) == set(socket_ids)
        # The per-case outcome only depends on the policy, not the shift counts.
        outcomes = {case["case"]: rules.simulate(context, case["case"], policy)
                    for case in context["cases"]}
        worst_tea = worst_meals = -1.0
        tea_witness = meal_witness = None
        for arrangement in arrangements:
            tea = meals = 0
            for index, case in enumerate(context["cases"]):
                outcome = outcomes[case["case"]]
                tea += arrangement[index] * outcome["spilled_cups"]
                meals += arrangement[index] * outcome["missed_meals"]
            tea_avg, meal_avg = tea / total, meals / total
            if tea_avg > worst_tea:
                worst_tea, tea_witness = tea_avg, arrangement
            if meal_avg > worst_meals:
                worst_meals, meal_witness = meal_avg, arrangement
        reports.append({"policy": policy, "worst_spilled_cups": worst_tea,
                        "worst_missed_meals": worst_meals,
                        "tea_witness": rules._witness(context, tea_witness),
                        "meal_witness": rules._witness(context, meal_witness)})
    return reports


def _current_note_state(db, context_id, context):
    """Minimum worst-tea still promise-able, honoring every collected note."""
    record, _ = _load_record(db, context_id)
    if record is None:
        raise ServiceError(409, "record_missing", "Submit a dispatch record before issuing notes")
    fixed = {socket: item["mode"] for socket, item in _issued_sockets(db, context_id).items()}
    reports = _remaining_analysis(context, record, fixed)
    floor = min(item["worst_spilled_cups"] for item in reports)
    best = min(reports, key=lambda item: (item["worst_spilled_cups"], item["worst_missed_meals"]))
    return record, reports, floor, best


def issue_note(db, data):
    """Sign one socket lending note before dispatch.

    Retries with the same note number return the original snapshot and never
    occupy the socket twice.  Issuance stops once the promised spilled-tea cap
    can no longer be honored after a correction.
    """
    inputs.fields(data, ("context_id", "note_no", "socket_id", "mode", "issued_at", "tea_cap"))
    context_id = inputs.token(data["context_id"], "context_id")
    note_no = inputs.token(data["note_no"], "note_no")
    socket_id = inputs.token(data["socket_id"], "socket_id")
    mode = inputs.token(data["mode"], "mode").lower()
    if mode not in rules.POLICIES:
        raise ValueError("mode must be recallable or full_barrel")
    at = inputs.timestamp(data["issued_at"], "issued_at")
    cap = inputs.number(data["tea_cap"], "tea_cap", 0, 10_000_000)
    context = _load_context(db, context_id)
    if socket_id not in {socket["id"] for socket in context["sockets"]}:
        raise ServiceError(404, "socket_unknown", "Note names a socket absent from the kitchen")

    previous = db.execute("SELECT * FROM tea_notes WHERE note_no=?", (note_no,)).fetchone()
    if previous:
        if previous["context_id"] != context_id or previous["socket_id"] != socket_id:
            raise ServiceError(409, "note_conflict", "Note number already names another socket")
        snapshot = json.loads(previous["snapshot"])
        if snapshot["mode"] != mode:
            raise ServiceError(409, "note_conflict", "Note number already signs another lending mode")
        return {"note_no": note_no, "context_id": context_id, "socket_id": socket_id,
                "replayed": True, "note": snapshot, "idempotent_replay": True}

    occupied = _issued_sockets(db, context_id)
    if socket_id in occupied:
        raise ServiceError(409, "socket_taken",
                           f"Socket {socket_id} already carries note {occupied[socket_id]['note_no']}")
    count = db.execute("SELECT COUNT(*) AS n FROM tea_notes WHERE context_id=?",
                       (context_id,)).fetchone()["n"]
    if count >= MAX_NOTES:
        raise ServiceError(409, "register_full", "Lending note register is full")

    record, reports, floor, best = _current_note_state(db, context_id, context)
    # Fix the requested mode for this socket and re-evaluate the remaining choice.
    trial = {existing_socket: detail["mode"] for existing_socket, detail in occupied.items()}
    trial[socket_id] = mode
    candidate_reports = _remaining_analysis(context, record, trial)
    candidate = min(candidate_reports,
                    key=lambda item: (item["worst_spilled_cups"], item["worst_missed_meals"]))
    if candidate["worst_spilled_cups"] > cap:
        db.execute("INSERT INTO tea_note_events(context_id,note_no,kind,detail) VALUES (?,?,?,?)",
                   (context_id, note_no, "stopped",
                    encode({"reason": "cap_untenable", "requested_cap": cap,
                            "minimum_worst_spilled_cups": candidate["worst_spilled_cups"],
                            "record_sequence": latest_record_sequence(db, context_id)})))
        raise ServiceError(409, "issuance_stopped",
                           f"Cap {cap} cannot be honored; minimum worst spill is "
                           f"{candidate['worst_spilled_cups']}")

    snapshot = {
        "note_no": note_no, "context_id": context_id, "socket_id": socket_id, "mode": mode,
        "recallable": mode == rules.RECALL,
        "record_sequence": latest_record_sequence(db, context_id),
        "signed_tea_cap": cap,
        "worst_spilled_cups": candidate["worst_spilled_cups"],
        "worst_missed_meals": candidate["worst_missed_meals"],
        "tea_witness": candidate["tea_witness"],
        "meal_witness": candidate["meal_witness"],
        "policy_after_issue": candidate["policy"],
        "load_ticket": rules.load_ticket(context),
        "issued_at": at,
    }
    db.execute("INSERT INTO tea_notes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               (note_no, context_id, socket_id, mode,
                latest_record_sequence(db, context_id), encode(snapshot), at, payload_hash(snapshot)))
    db.execute("INSERT INTO tea_note_events(context_id,note_no,kind,detail) VALUES (?,?,?,?)",
               (context_id, note_no, "issued", encode({"socket_id": socket_id, "mode": mode,
                                                        "record_sequence": snapshot["record_sequence"]})))
    return {"note_no": note_no, "context_id": context_id, "socket_id": socket_id,
            "replayed": False, "idempotent_replay": False, "note": snapshot}


def read_note(db, data):
    """Read back the immutable snapshot signed for a note number."""
    inputs.fields(data, ("note_no",))
    note_no = inputs.token(data["note_no"], "note_no")
    row = db.execute("SELECT snapshot FROM tea_notes WHERE note_no=?", (note_no,)).fetchone()
    if row is None:
        raise ServiceError(404, "note_unknown", "No lending note carries this number")
    snapshot = json.loads(row["snapshot"])
    correction = latest_record_sequence(db, snapshot["context_id"])
    return dict(snapshot) | {"current_record_sequence": correction,
                             "superseded_by_correction": correction != snapshot["record_sequence"]}


def note_history(db, data):
    inputs.fields(data, ("context_id",), ("note_no", "limit"))
    context_id = inputs.token(data["context_id"], "context_id")
    limit = inputs.number(data.get("limit", 50), "limit", 1, 200)
    if "note_no" in data:
        note_no = inputs.token(data["note_no"], "note_no")
        rows = db.execute("""
            SELECT event_id, note_no, kind, detail, created_at FROM tea_note_events
            WHERE context_id=? AND note_no=? ORDER BY event_id DESC LIMIT ?
        """, (context_id, note_no, limit))
    else:
        rows = db.execute("""
            SELECT event_id, note_no, kind, detail, created_at FROM tea_note_events
            WHERE context_id=? ORDER BY event_id DESC LIMIT ?
        """, (context_id, limit))
    events = [dict(row) | {"detail": json.loads(row["detail"])} for row in rows]
    return {"context_id": context_id, "events": events}


def compliance_floor(db, data):
    """Minimum worst spilled-tea average still promise-able for remaining sockets."""
    inputs.fields(data, ("context_id",))
    context_id = inputs.token(data["context_id"], "context_id")
    context = _load_context(db, context_id)
    record, reports, floor, best = _current_note_state(db, context_id, context)
    return {"context_id": context_id,
            "record_sequence": latest_record_sequence(db, context_id),
            "minimum_worst_spilled_cups": floor,
            "minimum_worst_missed_meals": best["worst_missed_meals"],
            "issued_sockets": _issued_sockets(db, context_id),
            "policy": best["policy"],
            "tea_witness": best["tea_witness"],
            "meal_witness": best["meal_witness"]}


def list_notes(db, data):
    inputs.fields(data, ("context_id",))
    context_id = inputs.token(data["context_id"], "context_id")
    rows = db.execute("""
        SELECT note_no, socket_id, mode, record_sequence, issued_at, snapshot
        FROM tea_notes WHERE context_id=? ORDER BY issued_at, note_no
    """, (context_id,))
    notes = []
    for row in rows:
        snapshot = json.loads(row["snapshot"])
        notes.append({"note_no": row["note_no"], "socket_id": row["socket_id"], "mode": row["mode"],
                      "record_sequence": row["record_sequence"], "issued_at": row["issued_at"],
                      "worst_spilled_cups": snapshot["worst_spilled_cups"],
                      "worst_missed_meals": snapshot["worst_missed_meals"]})
    return {"context_id": context_id, "notes": notes}


def simulate_case(db, data):
    """Run one arrival case under an explicit per-socket policy."""
    inputs.fields(data, ("context_id", "case", "policy"))
    context_id = inputs.token(data["context_id"], "context_id")
    context = _load_context(db, context_id)
    case = inputs.token(data["case"], "case")
    if not isinstance(data["policy"], dict) or not data["policy"]:
        raise ValueError("policy must map socket ids to recallable/full_barrel")
    policy = {inputs.token(key, "policy"): inputs.token(value, "policy").lower()
              for key, value in data["policy"].items()}
    return rules.simulate(context, case, policy)


def ticket(db, data):
    inputs.fields(data, ("context_id",))
    context_id = inputs.token(data["context_id"], "context_id")
    return rules.load_ticket(_load_context(db, context_id))
