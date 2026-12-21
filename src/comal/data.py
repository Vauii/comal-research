import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CRITERIA = ("instruction_following", "truthfulness", "honesty", "helpfulness")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Example:
    source: str
    prompt: str
    responses: tuple[str, ...]
    ratings: tuple[tuple[int, ...], ...]

    @classmethod
    def from_record(cls, record):
        prompt = record["instruction"].strip()
        answers = record["completions"]
        if not prompt or len(answers) != 4:
            return None

        responses = tuple(answer["response"].strip() for answer in answers)
        if not all(responses) or len(set(responses)) != 4:
            return None

        try:
            ratings = tuple(
                tuple(int(answer["annotations"][key]["Rating"]) for key in CRITERIA)
                for answer in answers
            )
        except (KeyError, TypeError, ValueError):
            return None
        if any(not 1 <= score <= 5 for row in ratings for score in row):
            return None
        return cls(record["source"], prompt, responses, ratings)


def _eligible_examples(directory):
    groups = defaultdict(list)
    seen = set()
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as records:
            for line in records:
                example = Example.from_record(json.loads(line))
                if example is not None and example.prompt not in seen:
                    groups[example.source].append(example)
                    seen.add(example.prompt)
    return groups


class UltraFeedbackDataset:
    """Rows are ordered by split, then source. Indices also address cached features."""

    def __init__(self, data_dir: str | Path):
        path = Path(data_dir) / "processed" / "reference.npz"
        if not path.exists():
            raise FileNotFoundError(f"Run notebook 00 first to create {path}")
        with np.load(path, allow_pickle=False) as archive:
            self._configure(json.loads(str(archive["config"])))
            records = json.loads(archive["records"].tobytes())
            self.examples = tuple(
                Example(source, prompt, tuple(answers), tuple(map(tuple, ratings)))
                for source, prompt, answers, ratings in records
            )
            self.group_ratings = archive["group_ratings"]
            self.preferences = archive["preferences"]
            self.judge = json.loads(str(archive["judge"]))

    def _configure(self, config):
        self.config = config
        self.seed = config["seed"]
        self.quotas = config["sources"]
        self.weights = {name: q["weight"] for name, q in self.quotas.items()}
        self.indices = {}
        start = 0
        for split in SPLITS:
            stop = start + sum(q[split] for q in self.quotas.values())
            self.indices[split] = np.arange(start, stop)
            start = stop

    @classmethod
    def from_raw(cls, data_dir: str | Path):
        """Select the original rows once, before building the reference judge."""
        root = Path(data_dir)
        self = cls.__new__(cls)
        self._configure(json.loads((root / "stratification.json").read_text()))
        groups = _eligible_examples(root / "raw" / "UltraFeedback")
        counts = {name: len(rows) for name, rows in groups.items()}
        expected = {name: q["eligible"] for name, q in self.quotas.items()}
        if counts != expected:
            raise ValueError(f"Eligible counts differ from stratification.json: {counts}")

        rng = random.Random(self.seed)
        parts = {split: [] for split in SPLITS}
        for source in sorted(groups):
            rows = groups[source]
            rng.shuffle(rows)
            quota = self.quotas[source]
            start = 0
            for split in SPLITS:
                stop = start + quota[split]
                if not start <= stop <= len(rows):
                    raise ValueError(f"Invalid {split} quota for {source}")
                parts[split].extend(rows[start:stop])
                start = stop
            if start != quota["total"]:
                raise ValueError(f"Inconsistent total for {source}")

        self.examples = tuple(row for rows in parts.values() for row in rows)
        return self

    def save_reference(self, data_dir, group_ratings, preferences, judge):
        path = Path(data_dir) / "processed" / "reference.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [(r.source, r.prompt, r.responses, r.ratings) for r in self]
        payload = json.dumps(records, ensure_ascii=False).encode()
        np.savez_compressed(
            path, records=np.frombuffer(payload, dtype=np.uint8),
            config=json.dumps(self.config), judge=json.dumps(judge),
            group_ratings=group_ratings, preferences=preferences,
        )
        return path

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]
