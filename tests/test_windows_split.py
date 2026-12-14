import pytest
from lemo_dataset.windows import FrameRef, make_windows, image_tokens, assert_budget
from lemo_dataset.split import grouped_split

def fr(i, w=1920, h=1080):
    return FrameRef(timestamp_sec=float(i), image_path=f"frames/x/frame_{i:06d}.jpg", width=w, height=h)

def test_image_tokens_patch16_merge2():
    # 1920/16=120, 1080/16=67.5 -> processor pads to patch grid; merged tokens = ceil grid /4 approx
    t = image_tokens(1920, 1080)
    assert 2000 < t < 2100  # ceil(1920/16)*ceil(1080/16)//4 = 120*68//4 = 2040

def test_windows_chronological_and_sizes():
    frames = [fr(i) for i in range(10)]
    ws = make_windows(frames, size=3, stride=3)
    assert [len(w.frames) for w in ws] == [3,3,3,1]
    assert ws[0].frames[0].timestamp_sec == 0.0 and ws[-1].frames[-1].timestamp_sec == 9.0

def test_over_budget_raises():
    frames = [fr(i) for i in range(10)]
    w = make_windows(frames, size=10, stride=10)[0]
    with pytest.raises(ValueError):
        assert_budget(w, max_image_tokens=1000)

def test_grouped_split_no_lineage_leakage():
    recs = []
    for slug in [f"style-{i}" for i in range(20)]:
        for k in range(3):
            recs.append({"id": f"{slug}-{k}", "lineage": slug})
    splits = grouped_split(recs, seed=42)
    seen = {}
    for name, rs in splits.items():
        for r in rs:
            assert seen.setdefault(r["lineage"], name) == name, f"leak {r['lineage']}"
    assert sum(len(v) for v in splits.values()) == 60
    assert set(splits) == {"train","validation","test"}

def test_heldout_styles_forced_to_test():
    recs = [{"id": f"s{i}-{k}", "lineage": f"s{i}"} for i in range(10) for k in range(2)]
    splits = grouped_split(recs, seed=1, heldout_styles={"s3"})
    assert all(r["lineage"] == "s3" for r in splits["test"] if r["id"].startswith("s3-"))
    assert any(r["lineage"] == "s3" for r in splits["test"])
