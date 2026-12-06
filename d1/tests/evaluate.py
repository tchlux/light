"""Compare paired, unadjusted top-label confidence on the supplied holdout."""
import argparse
import json
from pathlib import Path
import random
import sys
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualify import call


def summary(pairs):
    bins = [[] for _ in range(15)]
    for correct, confidence in pairs:
        bins[min(14, int(confidence * 15))].append(correct - confidence)
    return {"n": len(pairs), "accuracy": sum(ok for ok, _ in pairs) / len(pairs),
            "ece15": sum(abs(sum(b)) for b in bins) / len(pairs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Save ordered predictions for paired engine comparisons.")
    parser.add_argument("--timing", type=Path, help="Record wall-clock throughput on the varying holdout inputs.")
    parser.add_argument("--per-type", type=int, help="Sample this many cases per type with the fixed seed.")
    parser.add_argument("--compare-predictions", type=Path, help="Compare top labels with a full ordered holdout capture.")
    args = parser.parse_args()
    groups = {}
    predictions = []
    lines = args.input.read_text(encoding="utf8").splitlines()
    indices = list(range(len(lines)))
    if args.per_type is not None:
        kinds = {}
        for i, line in enumerate(lines):
            kinds.setdefault(json.loads(line)["question"]["type"], []).append(i)
        if not 1 <= args.per_type <= min(map(len, kinds.values())):
            parser.error("--per-type is outside the available holdout")
        rng = random.Random(20261205)
        indices = sorted(i for group in kinds.values() for i in rng.sample(group, args.per_type))
    start = perf_counter()
    for index in indices:
        row = json.loads(lines[index])
        question = row["question"]
        ans = call(f"http://127.0.0.1:{args.port}/v1/decide",
                   {"state": row["state"], "questions": {"answer": question}})["answers"]["answer"]
        if question["type"] == "choice":
            pred, conf = ans["choice"], ans["confidence"]
        else:
            yes = ans["noul"]
            pred, conf = ("true", yes) if yes >= 0.5 else ("false", 1 - yes)
        group = groups.setdefault(question["type"], {"baseline": [], "d1": []})
        group["baseline"].append((row["prior_prediction"] == row["target"], row["prior_confidence"]))
        group["d1"].append((pred == row["target"], conf))
        predictions.append([pred, conf])
        if len(indices) > 128 and len(predictions) % 128 == 0:
            print(f"{len(predictions)}/{len(indices)} decisions", file=sys.stderr, flush=True)
    elapsed = perf_counter() - start
    result = {k: {m: summary(p) for m, p in g.items()} for k, g in groups.items()}
    if args.compare_predictions:
        reference = json.loads(args.compare_predictions.read_text())
        assert len(reference) == len(lines)
        differing = [i for i, pred in zip(indices, predictions) if pred[0] != reference[i][0]]
        result["comparison"] = {"indices": indices, "matching_labels": len(indices) - len(differing), "differing_indices": differing,
            "max_top_confidence_change": max(abs(pred[1]-reference[i][1]) for i, pred in zip(indices, predictions)),
            "reference_correct": sum(reference[i][0] == json.loads(lines[i])["target"] for i in indices)}
    args.output.write_text(json.dumps(result, indent=2))
    if args.predictions:
        args.predictions.write_text(json.dumps(predictions))
    if args.timing:
        args.timing.write_text(json.dumps({"requests": len(indices), "seconds": elapsed,
                                          "requests_per_second": len(indices)/elapsed}, indent=2))
    print(json.dumps(result))
