"""Corpus metrics over deduplicated original references; no external downloads."""
from collections import Counter
import math
from rapidfuzz.distance import Levenshtein
from .latex_normalization import normalize_latex


def compute_metrics(records, normalize=True):
    if not records:
        raise ValueError('Cannot score an empty dataset')
    matches = [0] * 4
    totals = [0] * 4
    pred_length = ref_length = exact = 0
    distance = 0.0
    for row in records:
        prediction = row['prediction']
        reference = row['reference'] if normalize else row.get('raw_reference', row['reference'])
        if normalize:
            prediction = normalize_latex(prediction)
            reference = normalize_latex(reference)
        pred = prediction.split()
        ref = reference.split()
        exact += pred == ref
        distance += Levenshtein.normalized_distance(pred, ref)
        pred_length += len(pred)
        ref_length += len(ref)
        for order in range(1, 5):
            p = Counter(tuple(pred[i:i + order]) for i in range(len(pred) - order + 1))
            r = Counter(tuple(ref[i:i + order]) for i in range(len(ref) - order + 1))
            matches[order - 1] += sum((p & r).values())
            totals[order - 1] += sum(p.values())
    precisions = [m / t if t else 0.0 for m, t in zip(matches, totals)]
    bleu = 0.0
    if pred_length and all(precisions):
        brevity = min(1.0, math.exp(1 - ref_length / pred_length))
        bleu = brevity * math.exp(sum(math.log(p) for p in precisions) / 4)
    return {'ExpRate': exact / len(records), 'BLEU': bleu,
            'edit_distance': distance / len(records)}
