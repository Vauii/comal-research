import json
import numpy as np
from collections import Counter

from comal.data import CRITERIA, UltraFeedbackDataset


def test_stratified_selection(tmp_path):
    raw = tmp_path / "raw" / "UltraFeedback"
    raw.mkdir(parents=True)
    quota = dict(eligible=6, total=5, train=3, validation=1, test=1, weight=0.5)
    config = dict(seed=42, sources={"a": quota, "b": quota})
    (tmp_path / "stratification.json").write_text(json.dumps(config))
    answers = [
        dict(response=str(i), annotations={k: {"Rating": str(i)} for k in CRITERIA})
        for i in range(1, 5)
    ]
    rows = [
        dict(source=s, instruction=f"{s}{i}", completions=answers)
        for s in ("a", "b") for i in range(6)
    ]
    rows.extend([rows[0], dict(rows[0], instruction="bad", completions=answers[:3])])
    (raw / "sample.jsonl").write_text("\n".join(map(json.dumps, rows)))

    data = UltraFeedbackDataset.from_raw(tmp_path)
    assert data.examples == UltraFeedbackDataset.from_raw(tmp_path).examples
    assert len({row.prompt for row in data}) == len(data) == 10
    assert data.weights == {"a": 0.5, "b": 0.5}
    assert sorted(i for ids in data.indices.values() for i in ids) == list(range(10))
    for split, ids in data.indices.items():
        counts = Counter(data[i].source for i in ids)
        assert counts == {"a": quota[split], "b": quota[split]}

    ratings = np.repeat(np.array([r.ratings for r in data])[:, None], 3, axis=1)
    P = np.full((len(data), 4, 4), 0.5)
    data.save_reference(tmp_path, ratings, P, {"seed": 42})
    restored = UltraFeedbackDataset(tmp_path)
    assert restored.examples == data.examples
    np.testing.assert_array_equal(restored.group_ratings, ratings)
    np.testing.assert_array_equal(restored.preferences, P)
    for split in data.indices:
        np.testing.assert_array_equal(restored.indices[split], data.indices[split])
