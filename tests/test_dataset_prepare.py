from research.dataset_prepare import SOURCE, TARGET, prepare, source_label
import pytest

def sample():
    rows = []
    reviewed = []
    for i, source in enumerate(SOURCE):
        for j in range(12):
            path = f"{source}/{j}.mp4"
            r = dict(relative_path=path, source_label=source, sha256=f"{i}-{j}", file_size_bytes=1)
            rows.append(r)
            reviewed.append(dict(r, target_label=TARGET[i % 8], source_video_id=f"{i}-{j}", review_evidence="synthetic test"))
    return rows, reviewed

def test_nested_class():
    assert source_label({"relative_path":"wrapper/lying_down/a/1.mp4"}) == "lying down"

def test_deterministic_disjoint():
    rows, reviewed = sample()
    a = prepare(rows, reviewed)
    assert a == prepare(list(reversed(rows)), list(reversed(reviewed)))
    groups = {}
    for r in a:
        assert groups.setdefault(r["source_video_id"], r["split"]) == r["split"]
    assert len(a) == len(rows)

def test_missing_provenance():
    rows, reviewed = sample()
    reviewed[0]["source_video_id"] = ""
    with pytest.raises(ValueError):
        prepare(rows, reviewed)

def test_duplicate_conflict():
    rows, reviewed = sample()
    rows[1]["sha256"] = reviewed[1]["sha256"] = rows[0]["sha256"]
    with pytest.raises(ValueError):
        prepare(rows, reviewed)
