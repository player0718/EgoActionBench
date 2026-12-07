"""Candidate selection, one-to-one event matching and dataset-level metrics."""

from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction

from .inputs import APPLICABLE, FIELDS, ContractError, exact, interval, micros, ratios


def maximum_matching(edges):
    """Deterministic augmenting paths; maximize cardinality, never edge weight.

    IDs are local to a video. Iterative traversal also handles long chains
    without depending on Python's recursion limit.
    """
    adjacency = defaultdict(set)
    for g, p in edges:
        adjacency[g].add(p)
    adjacency = {g: sorted(ps) for g, ps in adjacency.items()}
    chosen, owner = {}, {}
    for root in sorted(adjacency):
        queue, seen_gt, previous = deque([root]), {root}, {}
        terminal = None
        while queue and terminal is None:
            g = queue.popleft()
            for p in adjacency[g]:
                if p in previous:
                    continue
                previous[p] = g
                if p not in owner:
                    terminal = p
                    break
                other = owner[p]
                if other not in seen_gt:
                    seen_gt.add(other)
                    queue.append(other)
        while terminal is not None:
            g = previous[terminal]
            displaced = chosen.get(g)
            chosen[g], owner[terminal] = terminal, g
            terminal = displaced
    return sorted(chosen.items())


def gt_aggregate(rows):
    n = len(rows)
    sums = {
        k: sum((Fraction(r["exact_scores"][k]) for r in rows), Fraction())
        for k in ("Content", "Semantic", "m_tIoU", "Hand")
    }
    fields = {}
    for k in FIELDS:
        values = [Fraction(r["field_credits"][k]) for r in rows if k in r["field_credits"]]
        total = sum(values, Fraction())
        fields[k] = {
            "applicable_GT_count": len(values),
            "credit_sum": exact(total),
            "score": float(100 * total / len(values)) if values else None,
        }
    return {
        "GT_count": n,
        "exact_sums": {k: exact(v) for k, v in sums.items()},
        "fields": fields,
        "scores": {k: float(100 * v / n) if n else None for k, v in sums.items()},
    }


def aggregate(rows, prediction_count, match_count):
    panel = gt_aggregate(rows)
    n = panel["GT_count"]
    if not 0 <= match_count <= min(n, prediction_count):
        raise ContractError("invalid one-to-one matching count")
    values = {k: Fraction(v) / n if n else None for k, v in panel["exact_sums"].items()}
    values["F1"] = Fraction(2 * match_count, n + prediction_count) if n + prediction_count else None
    values["Temporal"] = (values["m_tIoU"] + values["F1"]) / 2 if n else None
    values["EgoActionScore"] = (values["Temporal"] + values["Semantic"]) / 2 if n else None
    panel.update(
        exact_scores={k: exact(v) if v is not None else None for k, v in values.items()},
        scores={k: float(100 * v) if v is not None else None for k, v in values.items()},
        event_counts={
            "TP": match_count,
            "FP": prediction_count - match_count,
            "FN": n - match_count,
            "N_P": prediction_count,
            "N_G": n,
        },
    )
    return panel


@dataclass
class Candidate:
    reference: dict
    prediction: dict
    overlap: Fraction
    tiou: Fraction

    @property
    def key(self):
        return (
            self.reference["video_id"],
            self.reference["gt_id"],
            self.prediction["prediction_id"],
        )


def candidates(video, predictions, intervals, threshold):
    """Single-hand predictions compete across hands. Both-hand actions form a separate track."""
    pairs = []
    for ref in sorted(video["gt"], key=lambda action: action["gt_id"]):
        bounds = interval(ref, video["duration"])
        for pred in predictions:
            pred_bounds = intervals[(video["video_id"], pred["prediction_id"])]
            if pred_bounds is None or (ref["hand"] == "both") != (pred["hand"] == "both"):
                continue
            overlap, tiou = ratios(bounds, pred_bounds)
            if overlap > 0 and overlap >= threshold:
                pairs.append(Candidate(ref, pred, overlap, tiou))
    return pairs


def selection_order(pair, content):
    pred = pair.prediction
    return (
        -content,
        pred["hand"] != pair.reference["hand"],
        -pair.tiou,
        micros(pred["start"]),
        micros(pred["end"]),
        pred["prediction_id"],
    )


def score_video(video, pairs, judgments):
    """Select by content for each reference and separately match the positive event graph."""
    winners = {}
    edges = []
    for pair in pairs:
        credits = judgments[pair.key]
        content = sum(credits.values(), Fraction()) / len(credits)
        if content <= 0:
            continue
        _, gid, pid = pair.key
        edges.append((gid, pid))
        order = selection_order(pair, content)
        if gid not in winners or order < winners[gid][0]:
            winners[gid] = (order, pair, credits, content)

    rows = []
    for ref in sorted(video["gt"], key=lambda action: action["gt_id"]):
        gid = ref["gt_id"]
        prediction_id = None
        if gid in winners:
            _, winner, credits, content = winners[gid]
            prediction_id = winner.prediction["prediction_id"]
            hand = Fraction(winner.prediction["hand"] == ref["hand"])
            semantic = (hand + sum(credits.values(), Fraction())) / (1 + len(credits))
            tiou = winner.tiou
        else:
            credits = {k: Fraction() for k in FIELDS if ref["facet"][k]["status"] in APPLICABLE}
            content = semantic = tiou = hand = Fraction()
        values = {"Content": content, "Semantic": semantic, "m_tIoU": tiou, "Hand": hand}
        rows.append(
            {
                "video_id": video["video_id"],
                "gt_id": gid,
                "selected_prediction_id": prediction_id,
                "field_credits": {k: exact(v) for k, v in credits.items()},
                "exact_scores": {k: exact(v) for k, v in values.items()},
            }
        )
    matches = [
        {"video_id": video["video_id"], "gt_id": gid, "prediction_id": pid}
        for gid, pid in maximum_matching(edges)
    ]
    return rows, matches
