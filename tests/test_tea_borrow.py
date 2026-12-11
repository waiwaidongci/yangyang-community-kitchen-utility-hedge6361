"""Tea-cart power borrowing: tickets, simulation, record bounds and online notes."""
import threading
import time
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from service.application import Application
from service.domain import tea_borrow as rules
from service.domain.workflow import ACTIONS, READ_ACTIONS, REPLAY_ACTIONS, configure
from service.errors import ServiceError
from service.scenario import load_steps, play
from tests import FIXTURE_DIRECTORY


def car(cid, kind, socket_id, arrive, leave, amount, kw=4):
    return {"id": cid, "kind": kind, "socket": socket_id,
            "arrive_at": arrive, "leave_at": leave, "kw": kw, "amount": amount}


def worked_kitchen():
    """One 10 kW furnace, one 4 kW socket, the worked example from the brief."""
    return {
        "furnaces": [{"id": "f1", "peak_kw": 10, "from_at": 0, "until_at": 2000}],
        "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 2000, "rated_kw": 4}],
        "pots": [],
        "cases": [
            {"case": "both", "order": 1, "cars": [
                car("tea", "tea", "s1", 60, 300, 8), car("meal", "meal", "s1", 240, 420, 3)]},
            {"case": "tea_only", "order": 1, "cars": [car("tea", "tea", "s1", 60, 300, 8)]},
            {"case": "meal_only", "order": 1, "cars": [car("meal", "meal", "s1", 240, 420, 3)]},
            {"case": "quiet", "order": 1, "cars": []},
        ],
    }


class TicketTests(unittest.TestCase):
    def test_concurrent_pots_each_show_the_minimum_shared_headroom(self):
        context = rules.normalize_context({
            "furnaces": [{"id": "f1", "peak_kw": 10, "from_at": 0, "until_at": 1000}],
            "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4}],
            "pots": [
                {"id": "p1", "furnace": "f1", "start_at": 100, "end_at": 200, "kw": 3},
                {"id": "p2", "furnace": "f1", "start_at": 100, "end_at": 200, "kw": 3},
            ],
            "cases": [{"case": "quiet", "order": 1, "cars": []}],
        })
        ticket = rules.load_ticket(context)
        self.assertEqual([line["spare_kw"] for line in ticket["pots"]], [4, 4])

    def test_headroom_drops_only_while_the_second_pot_fires(self):
        context = rules.normalize_context({
            "furnaces": [{"id": "f1", "peak_kw": 10, "from_at": 0, "until_at": 1000}],
            "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4}],
            "pots": [
                {"id": "p1", "furnace": "f1", "start_at": 100, "end_at": 300, "kw": 3},
                {"id": "p2", "furnace": "f1", "start_at": 150, "end_at": 200, "kw": 3},
            ],
            "cases": [{"case": "quiet", "order": 1, "cars": []}],
        })
        by_pot = {line["pot"]: line["spare_kw"] for line in rules.load_ticket(context)["pots"]}
        self.assertEqual(by_pot, {"p1": 4, "p2": 4})
        furnace = context["furnaces"][0]
        self.assertEqual(rules.min_headroom(furnace, context["pots"], 100, 150), 7)
        self.assertEqual(rules.min_headroom(furnace, context["pots"], 200, 300), 7)
        self.assertEqual(rules.min_headroom(furnace, context["pots"], 100, 300), 4)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.context = rules.normalize_context(worked_kitchen())

    def test_worked_example_recall_spills_eight_protect_misses_three(self):
        recall = rules.simulate(self.context, "both", {"s1": rules.RECALL})
        protect = rules.simulate(self.context, "both", {"s1": rules.PROTECT})
        self.assertEqual((recall["spilled_cups"], recall["missed_meals"]), (8, 0))
        self.assertEqual((protect["spilled_cups"], protect["missed_meals"]), (0, 3))
        connected = {line["car"]: line["connected"] for line in recall["connections"]}
        self.assertEqual(connected, {"tea": True, "meal": True})
        recalled = {line["car"]: line.get("recalled", False) for line in recall["connections"]}
        self.assertEqual(recalled, {"tea": True, "meal": False})
        protected = {line["car"]: line["connected"] for line in protect["connections"]}
        self.assertEqual(protected, {"tea": True, "meal": False})

    def test_departures_settle_before_same_second_arrivals(self):
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 8, "from_at": 0, "until_at": 1000}],
            "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4}],
            "pots": [],
            "cases": [{"case": "handover", "order": 1, "cars": [
                car("early", "tea", "s1", 0, 100, 5),
                car("late", "meal", "s1", 100, 200, 4),
            ]}],
        }
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "handover", {"s1": rules.PROTECT})
        self.assertEqual(outcome["missed_meals"], 0)
        self.assertEqual(outcome["spilled_cups"], 0)

    def test_tea_car_that_cannot_connect_does_not_start_or_spill(self):
        # A 7 kW preparation pot leaves only 3 kW on an 8 kW furnace; the tea
        # car needs 4 kW, so it never starts and nothing is spilled.
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 8, "from_at": 0, "until_at": 1000}],
            "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4}],
            "pots": [{"id": "base", "furnace": "f1", "start_at": 0, "end_at": 500, "kw": 7}],
            "cases": [{"case": "no_room", "order": 1, "cars": [
                car("tea", "tea", "s1", 10, 200, 6, kw=4)]}],
        }
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "no_room", {"s1": rules.PROTECT})
        self.assertEqual((outcome["spilled_cups"], outcome["missed_meals"]), (0, 0))
        self.assertFalse(outcome["connections"][0]["connected"])

    def test_recall_only_helps_when_returning_power_actually_fits(self):
        # A steady 5 kW preparation load plus a 4 kW tea car already saturizes
        # the 9 kW furnace.  An 8 kW meal car cannot fit even after the tea car
        # returns its 4 kW (only 4 kW headroom would remain), so the tea barrel
        # must not be spilled in vain.
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 9, "from_at": 0, "until_at": 1000}],
            "sockets": [
                {"id": "a", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 8},
            ],
            "pots": [{"id": "base", "furnace": "f1", "start_at": 0, "end_at": 900, "kw": 5}],
            "cases": [{"case": "same_socket", "order": 1, "cars": [
                car("tea", "tea", "a", 0, 300, 9, kw=4),
                car("meal", "meal", "a", 100, 400, 4, kw=8),
            ]}],
        }
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "same_socket", {"a": rules.RECALL})
        self.assertEqual(outcome["spilled_cups"], 0)
        self.assertEqual(outcome["missed_meals"], 4)

    def test_distinct_sockets_keep_their_own_agreements(self):
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 20, "from_at": 0, "until_at": 1000}],
            "sockets": [
                {"id": "a", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
                {"id": "b", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
            ],
            "pots": [],
            "cases": [{"case": "parallel", "order": 1, "cars": [
                car("ta", "tea", "a", 0, 300, 7),
                car("ma", "meal", "a", 100, 400, 4),
                car("tb", "tea", "b", 0, 300, 5),
                car("mb", "meal", "b", 100, 400, 2),
            ]}],
        }
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "parallel", {"a": rules.RECALL, "b": rules.PROTECT})
        self.assertEqual(outcome["spilled_cups"], 7)   # only socket a's tea is recalled
        self.assertEqual(outcome["missed_meals"], 2)   # only socket b's meal misses out

    def test_roll_call_order_settles_simultaneous_requests_across_sockets(self):
        # A 6 kW furnace with two 4 kW sockets can serve only one 4 kW car at a
        # time.  Whichever car is listed first wins, regardless of identifiers.
        base = {
            "furnaces": [{"id": "f1", "peak_kw": 6, "from_at": 0, "until_at": 1000}],
            "sockets": [
                {"id": "a", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
                {"id": "b", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
            ],
            "pots": [],
        }
        cars = [car("first", "tea", "a", 100, 300, 5), car("second", "tea", "b", 100, 300, 6)]
        forward = rules.normalize_context(base | {"cases": [{"case": "tie", "order": 1, "cars": cars}]})
        reverse = rules.normalize_context(
            base | {"cases": [{"case": "tie", "order": 1, "cars": list(reversed(cars))}]})
        policy = {"a": rules.PROTECT, "b": rules.PROTECT}
        winner_forward = {line["car"]: line["connected"]
                          for line in rules.simulate(forward, "tie", policy)["connections"]}
        winner_reverse = {line["car"]: line["connected"]
                          for line in rules.simulate(reverse, "tie", policy)["connections"]}
        self.assertEqual(winner_forward, {"first": True, "second": False})
        self.assertEqual(winner_reverse, {"second": True, "first": False})

    def test_sockets_share_the_furnace_rating_not_just_their_own(self):
        # Two 4 kW sockets on one 7 kW furnace cannot both run a 4 kW car:
        # the furnace itself has only 3 kW headroom after the first connects.
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 7, "from_at": 0, "until_at": 1000}],
            "sockets": [
                {"id": "a", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
                {"id": "b", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
            ],
            "pots": [],
            "cases": [{"case": "two", "order": 1, "cars": [
                car("t1", "tea", "a", 0, 300, 5, kw=4),
                car("t2", "tea", "b", 0, 300, 6, kw=4),
            ]}],
        }
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "two", {"a": rules.PROTECT, "b": rules.PROTECT})
        connected = {line["car"]: line["connected"] for line in outcome["connections"]}
        self.assertEqual(connected, {"t1": True, "t2": False})
        self.assertEqual(outcome["spilled_cups"], 0)
        # Raising the furnace to 10 kW gives enough shared headroom for both.
        kitchen["furnaces"][0]["peak_kw"] = 10
        context = rules.normalize_context(kitchen)
        outcome = rules.simulate(context, "two", {"a": rules.PROTECT, "b": rules.PROTECT})
        self.assertTrue(all(line["connected"] for line in outcome["connections"]))


class RecordAndContractTests(unittest.TestCase):
    def setUp(self):
        self.context = rules.normalize_context(worked_kitchen())

    def test_worst_average_holds_for_every_consistent_arrangement(self):
        record = {"total_shifts": 2, "attendance": {"tea": 1, "meal": 1}}
        arrangements = list(rules.enumerate_arrangements(self.context["cases"],
                                                         rules.normalize_record(record, self.context["cases"])))
        # Either both appear together or never meet: the two documented shapes.
        self.assertIn((1, 0, 0, 1), arrangements)
        self.assertIn((0, 1, 1, 0), arrangements)
        choice = rules.choose_contract(self.context, record, caps=[0, 8])
        at_zero, at_eight = choice["caps"]
        self.assertEqual(at_zero["guaranteed_missed_meals"], 1.5)
        self.assertEqual(at_zero["actual_worst_spilled_cups"], 0.0)
        self.assertEqual(at_eight["guaranteed_missed_meals"], 0.0)
        self.assertEqual(at_eight["actual_worst_spilled_cups"], 4.0)
        # Every reported number comes with a witness from the feasible set.
        for cap in choice["caps"]:
            if cap["achievable"]:
                witness = tuple(cap["witness"]["shifts_by_case"][case["case"]]
                                for case in self.context["cases"])
                self.assertIn(witness, arrangements)

    def test_co_occurrence_record_forces_the_joint_shift(self):
        record = {"total_shifts": 1, "attendance": {"tea": 1, "meal": 1},
                  "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        arrangements = list(rules.enumerate_arrangements(self.context["cases"],
                                                         rules.normalize_record(record, self.context["cases"])))
        self.assertEqual(arrangements, [(1, 0, 0, 0)])
        choice = rules.choose_contract(self.context, record, caps=[0, 8])
        self.assertEqual(choice["caps"][0]["guaranteed_missed_meals"], 3.0)
        self.assertEqual(choice["caps"][1]["guaranteed_missed_meals"], 0.0)

    def test_inconsistent_record_cannot_open_an_order(self):
        bad = {"total_shifts": 2, "attendance": {"tea": 2, "meal": 0},
               "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        with self.assertRaises(ValueError):
            rules.normalize_record(bad, self.context["cases"])

    def test_case_shift_ceiling_is_respected(self):
        record = {"total_shifts": 2, "attendance": {"tea": 1, "meal": 1},
                  "case_shifts": {"both": 0}}
        arrangements = list(rules.enumerate_arrangements(self.context["cases"],
                                                         rules.normalize_record(record, self.context["cases"])))
        self.assertEqual(arrangements, [(0, 1, 1, 0)])

    def test_contract_choice_is_pareto_efficient_and_signs_tea_cap(self):
        record = {"total_shifts": 2, "attendance": {"tea": 1, "meal": 1}}
        choice = rules.choose_contract(self.context, record, caps=[8])
        frontier = {(item["policy"]["s1"], item["worst_spilled_cups"], item["worst_missed_meals"])
                    for item in choice["pareto_frontier"]}
        self.assertIn((rules.RECALL, 4.0, 0.0), frontier)
        self.assertIn((rules.PROTECT, 0.0, 1.5), frontier)
        # The signed average spill is the cap promised to the tea stall.
        self.assertEqual(choice["contract_worst_spilled_cups"], 0.0)

    def test_zero_loss_flag_distinguishes_separable_from_contending_cases(self):
        def kitchen(cases):
            return rules.normalize_context({
                "furnaces": [{"id": "f1", "peak_kw": 20, "from_at": 0, "until_at": 1000}],
                "sockets": [{"id": "s1", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 10}],
                "pots": [], "cases": cases})
        sequential = kitchen([{"case": "seq", "order": 1, "cars": [
            car("t", "tea", "s1", 0, 100, 5), car("m", "meal", "s1", 100, 200, 3)]}])
        record = {"total_shifts": 1, "attendance": {"t": 1, "m": 1}}
        self.assertTrue(rules.choose_contract(sequential, record, caps=[0])["zero_loss_possible"])
        overlapping = kitchen([{"case": "ov", "order": 1, "cars": [
            car("t", "tea", "s1", 0, 200, 8), car("m", "meal", "s1", 100, 250, 3, kw=10)]}])
        choice = rules.choose_contract(overlapping, record, caps=[0, 100])
        self.assertFalse(choice["zero_loss_possible"])
        # The signed note still states which loss is positive and by how much.
        self.assertEqual(choice["contract_worst_spilled_cups"], 0.0)
        self.assertEqual(choice["contract_worst_missed_meals"], 3.0)


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tea.sqlite3"
        self.app = Application(self.path, configure, ACTIONS, REPLAY_ACTIONS, READ_ACTIONS)
        self.kitchen = worked_kitchen()
        self.app.dispatch("register-tea-kitchen",
                          {"context_id": "kitchen-1", "kitchen": self.kitchen})

    def test_ticket_action_reports_four_kilowatt_spare(self):
        # Re-register with two concurrent pots to exercise the persisted ticket.
        kitchen = worked_kitchen()
        kitchen["pots"] = [
            {"id": "p1", "furnace": "f1", "start_at": 100, "end_at": 200, "kw": 3},
            {"id": "p2", "furnace": "f1", "start_at": 100, "end_at": 200, "kw": 3},
        ]
        self.app.dispatch("register-tea-kitchen", {"context_id": "kitchen-2", "kitchen": kitchen})
        ticket = self.app.dispatch("tea-preparation-ticket", {"context_id": "kitchen-2"})[0]
        self.assertEqual({line["pot"]: line["spare_kw"] for line in ticket["pots"]},
                         {"p1": 4, "p2": 4})

    def test_inconsistent_record_is_refused_and_analysis_reports_floor(self):
        good = {"total_shifts": 1, "attendance": {"tea": 1, "meal": 1},
                "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        self.app.dispatch("submit-tea-dispatch-record",
                          {"context_id": "kitchen-1", "record": good, "expected_sequence": 0})
        bad = {"total_shifts": 2, "attendance": {"tea": 2, "meal": 0},
               "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        with self.assertRaises(ServiceError) as failed:
            self.app.dispatch("submit-tea-dispatch-record",
                              {"context_id": "kitchen-1", "record": bad})
        self.assertEqual(failed.exception.code, "record_inconsistent")
        analysis = self.app.dispatch("analyze-tea-borrowing",
                                     {"context_id": "kitchen-1", "caps": [0, 8]})[0]
        self.assertEqual([item["cap"] for item in analysis["caps"]], [0, 8])

    def test_note_issue_readback_correction_and_idempotent_retry(self):
        record = {"total_shifts": 1, "attendance": {"tea": 1, "meal": 1},
                  "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        self.app.dispatch("submit-tea-dispatch-record",
                          {"context_id": "kitchen-1", "record": record,
                           "expected_sequence": 0})
        issued, first_replay = self.app.dispatch(
            "issue-tea-lending-note",
            {"context_id": "kitchen-1", "note_no": "note-1", "socket_id": "s1",
             "mode": "full_barrel", "issued_at": 1000, "tea_cap": 0}, "note-1")
        self.assertFalse(first_replay)
        snapshot = issued["note"]
        self.assertEqual(snapshot["worst_spilled_cups"], 0.0)
        self.assertEqual(snapshot["worst_missed_meals"], 3.0)
        # Retrying the same note number never occupies the socket twice: both
        # the application idempotency layer and the in-action guard recognize it.
        retry, second_replay = self.app.dispatch(
            "issue-tea-lending-note",
            {"context_id": "kitchen-1", "note_no": "note-1", "socket_id": "s1",
             "mode": "full_barrel", "issued_at": 1000, "tea_cap": 0}, "note-1")
        self.assertTrue(second_replay)
        self.assertEqual(retry["note"], snapshot)
        # Same note number without an outer key hits the in-action guard instead.
        inner_retry = self.app.dispatch(
            "issue-tea-lending-note",
            {"context_id": "kitchen-1", "note_no": "note-1", "socket_id": "s1",
             "mode": "full_barrel", "issued_at": 1000, "tea_cap": 0})[0]
        self.assertTrue(inner_retry["idempotent_replay"])
        self.assertEqual(inner_retry["note"], snapshot)
        # A late correction changes remaining conditions but not the collected note.
        corrected = {"total_shifts": 2, "attendance": {"tea": 1, "meal": 1}}
        self.app.dispatch("submit-tea-dispatch-record",
                          {"context_id": "kitchen-1", "record": corrected, "expected_sequence": 1})
        readback = self.app.dispatch("read-tea-lending-note", {"note_no": "note-1"})[0]
        self.assertEqual(readback["record_sequence"], 1)
        self.assertTrue(readback["superseded_by_correction"])
        self.assertEqual(readback["worst_missed_meals"], 3.0)
        self.assertEqual(readback["load_ticket"]["furnaces"][0]["furnace"], "f1")
        floor = self.app.dispatch("tea-compliance-floor", {"context_id": "kitchen-1"})[0]
        self.assertEqual(floor["issued_sockets"]["s1"]["mode"], "full_barrel")
        self.assertEqual(floor["minimum_worst_spilled_cups"], 0.0)

    def test_issuance_stops_when_promised_cap_becomes_untenable(self):
        record = {"total_shifts": 1, "attendance": {"tea": 1, "meal": 1},
                  "co_occurrence": [{"cars": ["tea", "meal"], "shifts": 1}]}
        self.app.dispatch("submit-tea-dispatch-record",
                          {"context_id": "kitchen-1", "record": record, "expected_sequence": 0})
        with self.assertRaises(ServiceError) as failed:
            self.app.dispatch(
                "issue-tea-lending-note",
                {"context_id": "kitchen-1", "note_no": "note-x", "socket_id": "s1",
                 "mode": "recallable", "issued_at": 1000, "tea_cap": 0})
        self.assertEqual(failed.exception.code, "issuance_stopped")
        # The refused note does not occupy the socket; a viable note still issues.
        issued = self.app.dispatch(
            "issue-tea-lending-note",
            {"context_id": "kitchen-1", "note_no": "note-ok", "socket_id": "s1",
             "mode": "full_barrel", "issued_at": 1001, "tea_cap": 0})[0]
        self.assertEqual(issued["note"]["mode"], "full_barrel")

    def test_notes_issue_across_all_sockets_and_remain_separate(self):
        kitchen = {
            "furnaces": [{"id": "f1", "peak_kw": 20, "from_at": 0, "until_at": 1000}],
            "sockets": [
                {"id": "a", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
                {"id": "b", "furnace": "f1", "from_at": 0, "until_at": 1000, "rated_kw": 4},
            ],
            "pots": [],
            "cases": [{"case": "c", "order": 1, "cars": [
                car("t", "tea", "a", 0, 300, 5)]}],
        }
        self.app.dispatch("register-tea-kitchen", {"context_id": "multi", "kitchen": kitchen})
        self.app.dispatch("submit-tea-dispatch-record", {
            "context_id": "multi",
            "record": {"total_shifts": 1, "attendance": {"t": 1}}, "expected_sequence": 0})
        for index, socket_id in enumerate(("a", "b")):
            note = self.app.dispatch("issue-tea-lending-note", {
                "context_id": "multi", "note_no": f"m-{index}", "socket_id": socket_id,
                "mode": "full_barrel", "issued_at": 100 + index, "tea_cap": 100})[0]
            self.assertEqual(note["socket_id"], socket_id)
        listing = self.app.dispatch("list-tea-lending-notes", {"context_id": "multi"})[0]
        self.assertEqual({item["socket_id"] for item in listing["notes"]}, {"a", "b"})
        # A second note for an occupied socket is refused rather than overwriting.
        with self.assertRaises(ServiceError) as failed:
            self.app.dispatch("issue-tea-lending-note", {
                "context_id": "multi", "note_no": "dup", "socket_id": "a",
                "mode": "recallable", "issued_at": 200, "tea_cap": 100})
        self.assertEqual(failed.exception.code, "socket_taken")

    def test_two_attendants_readback_sla_under_concurrent_corrections(self):
        record = {"total_shifts": 2, "attendance": {"tea": 1, "meal": 1}}
        self.app.dispatch("submit-tea-dispatch-record",
                          {"context_id": "kitchen-1", "record": record, "expected_sequence": 0})
        self.app.dispatch(
            "issue-tea-lending-note",
            {"context_id": "kitchen-1", "note_no": "sla-note", "socket_id": "s1",
             "mode": "full_barrel", "issued_at": 500, "tea_cap": 100})
        timings, errors = [], []

        def reader():
            for _ in range(20):
                start = time.perf_counter()
                try:
                    note = self.app.dispatch("read-tea-lending-note", {"note_no": "sla-note"})[0]
                    self.assertEqual(note["note_no"], "sla-note")
                except ServiceError as exc:  # pragma: no cover - exercised only on failure
                    errors.append(exc)
                timings.append((time.perf_counter() - start) * 1000)

        def corrector():
            for sequence in range(2, 7):
                new_record = {"total_shifts": sequence,
                              "attendance": {"tea": min(sequence, 1), "meal": min(sequence, 1)}}
                try:
                    self.app.dispatch(
                        "submit-tea-dispatch-record",
                        {"context_id": "kitchen-1", "record": new_record,
                         "expected_sequence": sequence - 1})
                except ServiceError:
                    pass

        threads = [threading.Thread(target=reader), threading.Thread(target=reader),
                   threading.Thread(target=corrector)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(timings), 40)
        within = sum(duration <= 60 for duration in timings)
        self.assertGreaterEqual(within, 38)
        # Even after corrections the same signed note and ticket remain visible.
        note = self.app.dispatch("read-tea-lending-note", {"note_no": "sla-note"})[0]
        self.assertEqual(note["socket_id"], "s1")
        self.assertIn("load_ticket", note)


if __name__ == "__main__":
    unittest.main()


class TeaFixtureScenario(unittest.TestCase):
    def test_tea_demo_fixture_replays_through_correction(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = Application(Path(directory.name) / "tea.sqlite3", configure, ACTIONS, REPLAY_ACTIONS, READ_ACTIONS)
        result = play(app, load_steps(FIXTURE_DIRECTORY / "tea_demo.json"))
        self.assertEqual(result["passed"], 11)
        note = app.dispatch("read-tea-lending-note", {"note_no": "tea-note-1"})[0]
        self.assertEqual(note["mode"], "full_barrel")
        self.assertTrue(note["superseded_by_correction"])
