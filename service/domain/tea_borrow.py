"""Tea-cart power borrowing on sockets attached to shared kitchen furnaces.

The module answers four related questions:

* ``load_ticket`` – the signed preparation ticket each furnace operator keeps:
  for every pot running on a furnace, the minimum spare kilowatts that remain
  available for borrowing during that pot's whole firing interval.
* ``simulate`` – one concrete arrival situation under a per-socket lending
  policy (recallable tea power or full-barrel protected power).
* ``analyze_cases`` – the worst-average losses that every shift arrangement
  consistent with a multi-shift dispatch record can produce, together with a
  witness arrangement proving each number.
* ``choose_contract`` – the Pareto-efficient per-socket contract to sign and
  the guaranteed missed-meal bound for every spilled-tea cap.

Everything in this module is pure: validation returns normalized plain
dictionaries and the persistence layer in ``tea_service.py`` stores the
results.  Times are UTC Unix seconds and all intervals are left-closed and
right-open.
"""
from collections import defaultdict
from itertools import product

from . import inventory as inputs

# Bounds keep the exhaustive parts (policies x feasible shift arrangements)
# deterministic and fast for the documented kitchen sizes.
MAX_FURNACES = 12
MAX_SOCKETS = 16
MAX_CASES = 8
MAX_CARS_PER_CASE = 12
MAX_TOTAL_SHIFTS = 400
MAX_CO_RECORDS = 8

RECALL = "recallable"      # 可叫退：取餐车一到可要求茶车退电
PROTECT = "full_barrel"    # 保整桶：茶车供到收车
POLICIES = (RECALL, PROTECT)


# ---------------------------------------------------------------------------
# Validation and normalization
# ---------------------------------------------------------------------------

def _interval(row, left="start_at", right="end_at"):
    start, end = inputs.timestamp(row[left], left), inputs.timestamp(row[right], right)
    if not start < end:
        raise ValueError(f"{left} must precede {right}")
    return start, end


def normalize_furnace(row):
    inputs.fields(row, ("id", "peak_kw", "from_at", "until_at"))
    start, end = _interval(row, "from_at", "until_at")
    return {"id": inputs.token(row["id"], "id"),
            "peak_kw": inputs.number(row["peak_kw"], "peak_kw", 1, 10_000),
            "from_at": start, "until_at": end}


def normalize_pot(row):
    inputs.fields(row, ("id", "furnace", "start_at", "end_at", "kw"))
    start, end = _interval(row)
    return {"id": inputs.token(row["id"], "id"),
            "furnace": inputs.token(row["furnace"], "furnace"),
            "start_at": start, "end_at": end,
            "kw": inputs.number(row["kw"], "kw", 1, 10_000)}


def normalize_socket(row):
    inputs.fields(row, ("id", "furnace", "from_at", "until_at", "rated_kw"))
    start, end = _interval(row, "from_at", "until_at")
    return {"id": inputs.token(row["id"], "id"),
            "furnace": inputs.token(row["furnace"], "furnace"),
            "from_at": start, "until_at": end,
            "rated_kw": inputs.number(row["rated_kw"], "rated_kw", 1, 10_000)}


def normalize_car(row):
    inputs.fields(row, ("id", "kind", "socket", "arrive_at", "leave_at", "kw", "amount"))
    kind = inputs.token(row["kind"], "kind").lower()
    if kind not in ("tea", "meal"):
        raise ValueError("car kind must be tea or meal")
    arrive, leave = _interval(row, "arrive_at", "leave_at")
    amount_name = "cups" if kind == "tea" else "meals"
    return {"id": inputs.token(row["id"], "id"), "kind": kind,
            "socket": inputs.token(row["socket"], "socket"),
            "arrive_at": arrive, "leave_at": leave,
            "kw": inputs.number(row["kw"], "kw", 1, 10_000),
            "amount": inputs.number(row["amount"], amount_name, 1, 1_000_000)}


def normalize_case(row, socket_ids):
    inputs.fields(row, ("case", "order", "cars"))
    name = inputs.token(row["case"], "case")
    order = inputs.number(row["order"], "order", 0, 10_000)
    if not isinstance(row["cars"], list) or not 0 <= len(row["cars"]) <= MAX_CARS_PER_CASE:
        raise ValueError(f"each arrival case lists 0–{MAX_CARS_PER_CASE} cars")
    cars, seen = [], set()
    for car in row["cars"]:
        normalized = normalize_car(car)
        if normalized["id"] in seen:
            raise ValueError("car identifiers must be distinct within a case")
        if normalized["socket"] not in socket_ids:
            raise ValueError(f"car {normalized['id']} uses an unknown socket")
        seen.add(normalized["id"])
        cars.append(normalized)
    if len({car["id"] for car in cars}) != len(cars):
        raise ValueError("duplicate car identifier in case")
    # Preserve the listed car order: it is the class roll-call order used to
    # settle simultaneous power requests across different sockets.
    return {"case": name, "order": order, "cars": cars}


def normalize_context(data):
    """Validate the shared kitchen description used by every analysis action."""
    inputs.fields(data, ("furnaces", "sockets", "cases"), ("pots",))
    if not isinstance(data["furnaces"], list) or not 1 <= len(data["furnaces"]) <= MAX_FURNACES:
        raise ValueError(f"Provide 1–{MAX_FURNACES} furnaces")
    furnaces, furnace_ids = [], set()
    for row in data["furnaces"]:
        furnace = normalize_furnace(row)
        if furnace["id"] in furnace_ids:
            raise ValueError("duplicate furnace identifier")
        furnace_ids.add(furnace["id"])
        furnaces.append(furnace)
    if not isinstance(data["sockets"], list) or not 1 <= len(data["sockets"]) <= MAX_SOCKETS:
        raise ValueError(f"Provide 1–{MAX_SOCKETS} sockets")
    sockets, socket_ids = [], set()
    for row in data["sockets"]:
        socket = normalize_socket(row)
        if socket["id"] in socket_ids:
            raise ValueError("duplicate socket identifier")
        if socket["furnace"] not in furnace_ids:
            raise ValueError(f"socket {socket['id']} attaches to an unknown furnace")
        furnace = next(item for item in furnaces if item["id"] == socket["furnace"])
        if not furnace["from_at"] <= socket["from_at"] < socket["until_at"] <= furnace["until_at"]:
            raise ValueError("socket availability must stay inside its furnace window")
        if socket["rated_kw"] > furnace["peak_kw"]:
            raise ValueError("socket rating cannot exceed the furnace rating")
        socket_ids.add(socket["id"])
        sockets.append(socket)
    pots = []
    for row in data.get("pots", []):
        pot = normalize_pot(row)
        if pot["furnace"] not in furnace_ids:
            raise ValueError(f"pot {pot['id']} fires on an unknown furnace")
        furnace = next(item for item in furnaces if item["id"] == pot["furnace"])
        if not furnace["from_at"] <= pot["start_at"] < pot["end_at"] <= furnace["until_at"]:
            raise ValueError("pot firing must stay inside its furnace window")
        if pot["kw"] > furnace["peak_kw"]:
            raise ValueError("pot load cannot exceed the furnace rating")
        pots.append(pot)
    if not isinstance(data["cases"], list) or not 1 <= len(data["cases"]) <= MAX_CASES:
        raise ValueError(f"Provide 1–{MAX_CASES} arrival cases, an empty case models a quiet shift")
    case_names = set()
    cases = []
    for row in data["cases"]:
        case = normalize_case(row, socket_ids)
        if case["case"] in case_names:
            raise ValueError("arrival case identifiers must be distinct")
        case_names.add(case["case"])
        cases.append(case)
    _validate_car_windows(furnaces, sockets, cases)
    return {"furnaces": furnaces, "sockets": sockets, "pots": pots, "cases": cases}


def _validate_car_windows(furnaces, sockets, cases):
    furnace_by_id = {item["id"]: item for item in furnaces}
    socket_by_id = {item["id"]: item for item in sockets}
    for case in cases:
        for car in case["cars"]:
            socket = socket_by_id[car["socket"]]
            furnace = furnace_by_id[socket["furnace"]]
            if not socket["from_at"] <= car["arrive_at"] < car["leave_at"] <= socket["until_at"]:
                raise ValueError(f"car {car['id']} must operate inside the socket availability window")
            if car["kw"] > socket["rated_kw"]:
                raise ValueError(f"car {car['id']} exceeds the socket rating")
            if car["kw"] > furnace["peak_kw"]:
                raise ValueError(f"car {car['id']} exceeds the furnace rating")
            # Contention with preparation pots or other cars is a runtime
            # outcome settled by simulate(), not a registration-time error.


def normalize_record(data, cases):
    """Validate the multi-shift dispatch record against known case names."""
    inputs.fields(data, ("total_shifts", "attendance"), ("co_occurrence", "case_shifts"))
    total = inputs.number(data["total_shifts"], "total_shifts", 1, MAX_TOTAL_SHIFTS)
    case_names = {case["case"] for case in cases}
    car_names = sorted({car["id"] for case in cases for car in case["cars"]})
    attendance_raw = data["attendance"]
    if not isinstance(attendance_raw, dict) or not attendance_raw:
        raise ValueError("attendance must record at least one car")
    if set(attendance_raw) - set(car_names):
        raise ValueError("attendance mentions a car absent from every arrival case")
    attendance = {}
    for name, value in attendance_raw.items():
        count = inputs.number(value, f"attendance.{name}", 0, total)
        attendance[name] = count
    case_shifts = {}
    for name, value in (data.get("case_shifts") or {}).items():
        if name not in case_names:
            raise ValueError(f"case_shifts references unknown case {name}")
        case_shifts[name] = inputs.number(value, f"case_shifts.{name}", 0, total)
    co_records = []
    for index, row in enumerate(data.get("co_occurrence", [])):
        inputs.fields(row, ("cars", "shifts"))
        if not isinstance(row["cars"], list) or not 2 <= len(row["cars"]) <= MAX_CARS_PER_CASE:
            raise ValueError("co_occurrence needs a list of at least two car identifiers")
        cars = []
        for name in row["cars"]:
            token = inputs.token(name, "co_occurrence.cars")
            if token not in car_names:
                raise ValueError(f"co_occurrence mentions unknown car {token}")
            cars.append(token)
        if len(set(cars)) != len(cars):
            raise ValueError("co_occurrence cars must be distinct")
        shifts = inputs.number(row["shifts"], f"co_occurrence[{index}].shifts", 0, total)
        co_records.append({"cars": tuple(sorted(cars)), "shifts": shifts})
    if len(co_records) > MAX_CO_RECORDS:
        raise ValueError(f"at most {MAX_CO_RECORDS} co_occurrence records are supported")
    record = {"total_shifts": total, "attendance": attendance,
              "case_shifts": case_shifts, "co_occurrence": co_records}
    if not feasible_arrangements(cases, record):
        raise ValueError("dispatch record is inconsistent: no shift arrangement can satisfy it")
    return record


# ---------------------------------------------------------------------------
# Furnace load curve and the preparation ticket
# ---------------------------------------------------------------------------

def load_curve(pots, start, end):
    """Yield (segment_start, segment_end, simultaneous pot kw) segments."""
    events = defaultdict(int)
    events.update({start: 0, end: 0})
    for pot in pots:
        low, high = max(start, pot["start_at"]), min(end, pot["end_at"])
        if low < high:
            events[low] += pot["kw"]
            events[high] -= pot["kw"]
    level, timeline = 0, sorted(events)
    for point, nxt in zip(timeline, timeline[1:]):
        level += events[point]
        yield point, nxt, level


def min_headroom(furnace, pots, start, end):
    """Minimum spare kilowatts on the furnace over [start, end)."""
    peak = furnace["peak_kw"]
    return min(peak - used for _, _, used in load_curve(pots, start, end))


def load_ticket(context):
    """The signed preparation ticket.

    Each pot line shows the minimum spare kilowatts that remain borrowable for
    the whole firing interval of that pot, accounting for every pot firing on
    the same furnace at the same time.  A 10 kW furnace with two concurrent
    3 kW pots therefore shows 4 kW spare on both lines, never 7 kW.
    """
    furnaces = {item["id"]: item for item in context["furnaces"]}
    grouped = defaultdict(list)
    for pot in context["pots"]:
        grouped[pot["furnace"]].append(pot)
    lines = []
    for pot in sorted(context["pots"], key=lambda item: (item["furnace"], item["start_at"], item["id"])):
        furnace = furnaces[pot["furnace"]]
        spare = min_headroom(furnace, grouped[pot["furnace"]], pot["start_at"], pot["end_at"])
        lines.append({"pot": pot["id"], "furnace": furnace["id"],
                      "start_at": pot["start_at"], "end_at": pot["end_at"], "pot_kw": pot["kw"],
                      "peak_kw": furnace["peak_kw"], "spare_kw": spare})
    return {"furnaces": [{"furnace": item["id"], "peak_kw": item["peak_kw"],
                          "spare_kw": min_headroom(item, grouped[item["id"]],
                                                   item["from_at"], item["until_at"])}
                         for item in sorted(furnaces.values(), key=lambda value: value["id"])],
            "pots": lines}


# ---------------------------------------------------------------------------
# Single-arrival simulation
# ---------------------------------------------------------------------------

def _power_ok(furnace, committed, start, end, extra_kw):
    """True when adding extra_kw over [start,end) keeps the furnace safe."""
    peak = furnace["peak_kw"]
    for left, right, used in load_curve(committed, start, end):
        if used + extra_kw > peak:
            return False
    return True


def simulate(context, case_name, policy):
    """Run one arrival situation under a mapping socket -> RECALL/PROTECT.

    Returns the connected interval of every car plus the two loss counters:
    spilled tea cups (a tea car cut off mid-brew) and missed meals (a meal car
    that never connected).
    """
    if not isinstance(policy, dict):
        raise ValueError("policy must map every socket to a lending mode")
    if set(policy) != {item["id"] for item in context["sockets"]}:
        raise ValueError("policy must name every socket exactly once")
    if any(mode not in POLICIES for mode in policy.values()):
        raise ValueError("policy mode must be recallable or full_barrel")
    case = next((item for item in context["cases"] if item["case"] == case_name), None)
    if case is None:
        raise ValueError(f"unknown arrival case {case_name}")
    furnaces = {item["id"]: item for item in context["furnaces"]}
    sockets = {item["id"]: item for item in context["sockets"]}

    # committed[socket] keeps the active car power intervals on the furnace.
    committed = defaultdict(list)
    # base_load[furnace] is the immutable preparation (pot) draw on that furnace.
    base_load = defaultdict(list)
    for pot in context["pots"]:
        base_load[pot["furnace"]].append(
            {"start_at": pot["start_at"], "end_at": pot["end_at"], "kw": pot["kw"], "car": "prep"})
    active = {}          # car id -> running record
    connected = {}       # car id -> connection record, retained after departure
    spilled_cups = 0
    missed_meals = 0
    events = defaultdict(lambda: {"depart": [], "arrive": []})
    for car in case["cars"]:
        events[car["arrive_at"]]["arrive"].append(car)
        events[car["leave_at"]]["depart"].append(car)
    # The case's car order is the class roll-call order; preserve it via the
    # list position instead of sorting identifiers, which would reorder cars.
    arrival_rank = {car["id"]: index for index, car in enumerate(case["cars"])}

    def furnace_of(socket_id):
        return furnaces[sockets[socket_id]["furnace"]]

    def furnace_load(socket_id):
        # Preparation pots plus every car on every socket of this furnace:
        # sockets share the furnace rating even though each has its own occupant.
        furnace_id = sockets[socket_id]["furnace"]
        load = list(base_load[furnace_id])
        for other_id, intervals in committed.items():
            if sockets[other_id]["furnace"] == furnace_id:
                load.extend(intervals)
        return load

    def can_connect(car):
        socket = sockets[car["socket"]]
        if active_on_socket(car["socket"]) is not None:
            return False
        return _power_ok(furnace_of(car["socket"]), furnace_load(car["socket"]),
                         car["arrive_at"], car["leave_at"], car["kw"])

    def active_on_socket(socket_id):
        return next((cid for cid, item in active.items() if item["socket"] == socket_id), None)

    def connect(car, at):
        record = dict(car)
        record["connected_at"] = at
        active[car["id"]] = record
        connected[car["id"]] = {"connected_at": at, "end_at": car["leave_at"]}
        committed[car["socket"]].append(
            {"start_at": at, "end_at": car["leave_at"], "kw": car["kw"], "car": car["id"]})

    def disconnect(car_id, at, spilled):
        record = active.pop(car_id)
        # Drop the car's power interval entirely: a recalled tea car stops
        # drawing power immediately, so nothing zero-length lingers in the curve.
        committed[record["socket"]] = [
            interval for interval in committed[record["socket"]] if interval["car"] != car_id]
        if car_id in connected:
            # A recalled car did connect, but its run ends at the recall time.
            connected[car_id]["end_at"] = at
            connected[car_id]["recalled"] = spilled and record["kind"] == "tea"
        if spilled and record["kind"] == "tea":
            nonlocal spilled_cups
            spilled_cups += record["amount"]
        return record

    for at in sorted(events):
        # Same second: every scheduled departure (and early return) settles first.
        for car in sorted(events[at]["depart"], key=lambda item: item["id"]):
            if car["id"] in active:
                disconnect(car["id"], at, spilled=False)
        # Arrivals follow the class roll-call order recorded for the case;
        # same-second departures have already been settled above.
        for car in sorted(events[at]["arrive"], key=lambda item: arrival_rank[item["id"]]):
            if can_connect(car):
                connect(car, at)
                continue
            if car["kind"] != "meal" or policy[car["socket"]] != RECALL:
                if car["kind"] == "meal":
                    missed_meals += car["amount"]
                # A tea car that cannot plug in simply does not start: no spill.
                continue
            # Recallable socket: the meal car may ask the active tea car to
            # return power, but only when doing so actually lets the meal car
            # connect – a tea barrel is never spilled in vain.
            occupant_id = active_on_socket(car["socket"])
            occupant = active.get(occupant_id) if occupant_id else None
            if occupant is None or occupant["kind"] != "tea":
                missed_meals += car["amount"]
                continue

            def fits_after_recall():
                # Recompute the furnace curve as if the tea car had already
                # returned the socket; preparation pots keep drawing power.
                candidate = [interval for interval in furnace_load(car["socket"])
                             if interval["car"] != occupant_id]
                return _power_ok(furnace_of(car["socket"]), candidate,
                                 car["arrive_at"], car["leave_at"], car["kw"])

            if not fits_after_recall():
                missed_meals += car["amount"]
                continue
            disconnect(occupant_id, at, spilled=True)
            if can_connect(car):
                connect(car, at)
            else:
                missed_meals += car["amount"]

    connections = []
    for car in case["cars"]:
        record = connected.get(car["id"])
        connections.append({
            "car": car["id"], "kind": car["kind"], "socket": car["socket"],
            "connected": record is not None,
            "recalled": bool(record and record.get("recalled", False)),
            "connected_at": record["connected_at"] if record else None,
            "end_at": record["end_at"] if record else None,
        })
    return {"case": case_name, "policy": dict(policy), "connections": connections,
            "spilled_cups": spilled_cups, "missed_meals": missed_meals}


# ---------------------------------------------------------------------------
# Feasible shift arrangements and worst-average analysis
# ---------------------------------------------------------------------------

def _case_membership(cases):
    """car -> list of case indices containing that car."""
    membership = defaultdict(list)
    for index, case in enumerate(cases):
        for car in case["cars"]:
            membership[car["id"]].append(index)
    return membership


def _arrangement_search(cases, record, stop_first):
    """Shared depth-first enumeration of record-consistent arrangements.

    When ``stop_first`` is set the generator returns as soon as one feasible
    arrangement exists; otherwise every arrangement is yielded.  Pruning uses
    only exact bounds against the still-unfilled case positions.
    """
    total = record["total_shifts"]
    attendance, co_records = record["attendance"], record["co_occurrence"]
    case_limits = dict(record.get("case_shifts") or {})
    membership = _case_membership(cases)
    limits = [case_limits.get(case["case"], total) for case in cases]
    counts = [0] * len(cases)

    def suffix_capacity(remaining, position, indices):
        # Largest total still assignable to the given later positions when the
        # unfilled cases are filled in positional order.
        capacity = 0
        pool = remaining
        for index in sorted(i for i in indices if i >= position):
            if pool <= 0:
                break
            take = min(limits[index], pool)
            capacity += take
            pool -= take
        return capacity

    def prune(remaining, position):
        for car, needed in attendance.items():
            have = sum(counts[i] for i in membership[car] if i < position)
            if have > needed or have + suffix_capacity(remaining, position, membership[car]) < needed:
                return True
        for co in co_records:
            indices = [index for index, case in enumerate(cases)
                       if all(any(car["id"] == name for car in case["cars"]) for name in co["cars"])]
            have = sum(counts[i] for i in indices if i < position)
            if have > co["shifts"] or have + suffix_capacity(remaining, position, indices) < co["shifts"]:
                return True
        return False

    def fill(position, remaining):
        if position == len(cases):
            if remaining == 0:
                yield tuple(counts)
            return
        upper = min(limits[position], remaining)
        for value in range(upper + 1):
            counts[position] = value
            left = remaining - value
            if not prune(left, position + 1):
                yield from fill(position + 1, left)
        counts[position] = 0

    found = False
    for arrangement in fill(0, total):
        found = True
        if stop_first:
            yield arrangement
            return
        yield arrangement
    if stop_first and not found:
        return


def feasible_arrangements(cases, record):
    """Whether non-negative integer case counts satisfy the whole record."""
    return next(_arrangement_search(cases, record, stop_first=True), None) is not None


def enumerate_arrangements(cases, record):
    """Yield every tuple of per-case shift count consistent with the record."""
    yield from _arrangement_search(cases, record, stop_first=False)


def _case_outcomes(context):
    """Loss outcome per case under every full socket policy combination."""
    socket_ids = [socket["id"] for socket in sorted(context["sockets"], key=lambda item: item["id"])]
    outcomes = {}
    for choices in product(POLICIES, repeat=len(socket_ids)):
        policy = dict(zip(socket_ids, choices))
        outcomes[policy_key(policy)] = {
            case["case"]: simulate(context, case["case"], policy)
            for case in context["cases"]
        }
    return socket_ids, outcomes


def policy_key(policy):
    return tuple((socket, policy[socket]) for socket in sorted(policy))


def analyze_cases(context, record):
    """Worst-average losses over every record-consistent shift arrangement.

    For each socket policy the result reports the worst average spilled cups
    and missed meals across arrangements, and a witness arrangement (per-case
    shift counts) proving each worst value.
    """
    record = normalize_record(record, context["cases"])
    socket_ids, outcomes = _case_outcomes(context)
    arrangements = list(enumerate_arrangements(context["cases"], record))
    if not arrangements:
        raise ValueError("dispatch record is inconsistent: no shift arrangement can satisfy it")
    total = record["total_shifts"]
    policies = []
    for key in sorted(outcomes):
        per_case = outcomes[key]
        worst_tea = worst_meals = -1
        tea_witness = meal_witness = None
        for arrangement in arrangements:
            tea = sum(arrangement[i] * per_case[context["cases"][i]["case"]]["spilled_cups"]
                      for i in range(len(context["cases"]))) / total
            meals = sum(arrangement[i] * per_case[context["cases"][i]["case"]]["missed_meals"]
                        for i in range(len(context["cases"]))) / total
            if tea > worst_tea:
                worst_tea, tea_witness = tea, arrangement
            if meals > worst_meals:
                worst_meals, meal_witness = meals, arrangement
        policies.append({
            "policy": dict(key),
            "worst_spilled_cups": worst_tea,
            "worst_missed_meals": worst_meals,
            "tea_witness": _witness(context, tea_witness),
            "meal_witness": _witness(context, meal_witness),
        })
    return {"total_shifts": total, "arrangement_count": len(arrangements),
            "policies": policies,
            "arrangements": [_witness(context, arrangement) for arrangement in arrangements]}


def _witness(context, arrangement):
    return {"shifts_by_case": {context["cases"][i]["case"]: arrangement[i]
                               for i in range(len(context["cases"]))}}


# ---------------------------------------------------------------------------
# Contract selection and cap guarantees
# ---------------------------------------------------------------------------

def _pareto(policies):
    """Keep policies not dominated on (worst tea, worst meals)."""
    efficient = []
    for candidate in policies:
        dominated = any(
            other is not candidate
            and other["worst_spilled_cups"] <= candidate["worst_spilled_cups"]
            and other["worst_missed_meals"] <= candidate["worst_missed_meals"]
            and (other["worst_spilled_cups"] < candidate["worst_spilled_cups"]
                 or other["worst_missed_meals"] < candidate["worst_missed_meals"])
            for other in policies)
        if not dominated:
            efficient.append(candidate)
    return efficient


def choose_contract(context, record, caps):
    """Choose the Pareto-efficient contract and answer every spilled-tea cap.

    For each cap the response carries the lowest guaranteed missed-meal bound
    that holds for every record-consistent arrangement, plus the witness
    arrangement proving it and the actual worst spilled-tea average.
    """
    analysis = analyze_cases(context, record)
    policies = analysis["policies"]
    efficient = _pareto(policies)
    # Sign the contract that spills the least tea, breaking ties toward the
    # contract that also misses the fewest meals.
    chosen = sorted(efficient, key=lambda item: (item["worst_spilled_cups"],
                                                 item["worst_missed_meals"]))[0]
    cap_reports = []
    for cap in sorted(caps):
        cap = inputs.number(cap, "tea_cap", 0, 10_000_000)
        eligible = [item for item in policies if item["worst_spilled_cups"] <= cap]
        if eligible:
            best = min(eligible, key=lambda item: (item["worst_missed_meals"],
                                                   item["worst_spilled_cups"]))
            report = {"cap": cap, "achievable": True,
                      "guaranteed_missed_meals": best["worst_missed_meals"],
                      "actual_worst_spilled_cups": best["worst_spilled_cups"],
                      "policy": best["policy"], "witness": best["meal_witness"]}
        else:
            floor = min(policies, key=lambda item: item["worst_spilled_cups"])
            report = {"cap": cap, "achievable": False,
                      "minimum_worst_spilled_cups": floor["worst_spilled_cups"],
                      "guaranteed_missed_meals": None,
                      "actual_worst_spilled_cups": None, "policy": None, "witness": None}
        cap_reports.append(report)
    zero_possible = any(item["worst_spilled_cups"] == 0 and item["worst_missed_meals"] == 0
                        for item in policies)
    return {"contract": chosen["policy"],
            "contract_worst_spilled_cups": chosen["worst_spilled_cups"],
            "contract_worst_missed_meals": chosen["worst_missed_meals"],
            "zero_loss_possible": zero_possible,
            "tea_witness": chosen["tea_witness"],
            "meal_witness": chosen["meal_witness"],
            "pareto_frontier": [
                {"policy": item["policy"], "worst_spilled_cups": item["worst_spilled_cups"],
                 "worst_missed_meals": item["worst_missed_meals"]} for item in efficient
            ],
            "caps": cap_reports,
            "total_shifts": analysis["total_shifts"],
            "arrangement_count": analysis["arrangement_count"]}
