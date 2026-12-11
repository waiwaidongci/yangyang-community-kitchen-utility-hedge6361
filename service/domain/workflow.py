"""Connect measured operation evidence to incident reports and live decisions."""
from . import diagnostics, dispatches, inventory, observations
from . import kitchen_load as rules
from . import tea_service


def configure(db):
    inventory.configure(db)
    observations.configure(db)
    diagnostics.configure(db)
    dispatches.configure(db)
    tea_service.configure(db)


def stage(db, data):
    return inventory.stage(db, data, rules.asset)


def record(db, data):
    frame = observations.append(db, data, rules.measurement)
    return diagnostics.report(db, frame, rules.analyze)


def recommend(db, data):
    return dispatches.compose(db, data, rules)


ACTIONS = {
    "stage-kitchen-utility-capacity": stage,
    "publish-kitchen-prep-capacity": inventory.publish,
    "measure-kitchen-furnace-load": record,
    "rank-kitchen-prep-hedges": recommend,
    "release-preparation-slots": dispatches.release,
    "inventory-history": inventory.history,
    "diagnose-incidents": diagnostics.review,
    "incident-history": diagnostics.events,
    "compare-invariant-residuals": diagnostics.drift,
    "list-inventory-incidents": diagnostics.open_by_inventory,
    "list-measurement-frames": observations.history,
    "list-measurement-streams": observations.streams,
    "inspect-measurements-at": observations.by_time,
    "compare-measurement-frames": observations.difference,
    "inspect-recommendation": dispatches.inspect,
    "inspect-release": dispatches.receipt_detail,
    "list-releases": dispatches.release_history,
    "register-tea-kitchen": tea_service.register_context,
    "submit-tea-dispatch-record": tea_service.submit_record,
    "analyze-tea-borrowing": tea_service.analyze,
    "issue-tea-lending-note": tea_service.issue_note,
    "read-tea-lending-note": tea_service.read_note,
    "list-tea-lending-notes": tea_service.list_notes,
    "tea-lending-note-history": tea_service.note_history,
    "tea-compliance-floor": tea_service.compliance_floor,
    "simulate-tea-arrival-case": tea_service.simulate_case,
    "tea-preparation-ticket": tea_service.ticket,
    **getattr(rules, "ACTIONS", {}),
}

# Note issuance and record submission carry caller request ids, but reads do not.
REPLAY_ACTIONS = {
    "register-tea-kitchen", "submit-tea-dispatch-record", "issue-tea-lending-note",
}

# Read-only actions served through a read-only WAL connection without taking
# the writer lock, keeping note readbacks fast while corrections are committing.
READ_ACTIONS = {
    "read-tea-lending-note", "list-tea-lending-notes", "tea-lending-note-history",
    "tea-compliance-floor", "tea-preparation-ticket", "analyze-tea-borrowing",
    "simulate-tea-arrival-case",
    "inspect-recommendation", "inspect-release", "list-releases",
    "diagnose-incidents", "incident-history", "compare-invariant-residuals",
    "list-inventory-incidents", "list-measurement-frames", "list-measurement-streams",
    "inspect-measurements-at", "compare-measurement-frames", "inventory-history",
}
