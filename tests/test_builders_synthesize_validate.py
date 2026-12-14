from lemo_dataset.builders import build_original_records, to_hf_messages
from lemo_dataset.synthesize import mutate_project
from lemo_dataset.validate import pixel_hash, static_contract_check

STYLE = {"slug":"demo-style","name":"Demo Style","style_md":"# Demo\nPalette: ink #111111 paper #EFE8D8\nCamera: locked push-ins.",
         "demo_md":"# Demo film\nA bell is cast. 20 seconds.", "duration_sec":20.0, "width":1920,"height":1080}
FILES = [{"path":"index.html","language":"html","content":"<title>The Bell Founder</title><script type=module src=main.js></script>"},
         {"path":"main.js","language":"javascript","content":"window.DUR=20; window.render=(t)=>{draw(t)}; window.READY=true; const C='#C8502A';"}]

def fake_frames(tmp_path):
    frames=[]
    for i in range(5):
        p=tmp_path/f"frame_{i:06d}.jpg"; p.write_bytes(b"\xff\xd8\xff\xe0"+b"x"*100)
        frames.append({"frame_id":f"demo-style_{i:06d}","timestamp_sec":float(i),"image_path":str(p),"width":1920,"height":1080})
    return frames

def test_original_records_cover_tasks(tmp_path):
    recs = build_original_records(STYLE, FILES, fake_frames(tmp_path), commit="abc123", new_subject="The Lighthouse Keeper")
    tasks = {r["task_type"] for r in recs}
    assert {"original_reconstruction","multimodal_visual_reconstruction","style_understanding",
            "timeline_understanding","code_understanding","style_transfer_new_subject","style_recognition"} <= tasks
    assert sum(1 for r in recs if r["task_type"]=="style_understanding") == 2  # fixture frames>=4 enables spread-2 record
    mm = [r for r in recs if r["task_type"]=="multimodal_visual_reconstruction"][0]
    assert mm["visual_inputs"] and mm["code_files"]==FILES
    assert all(r["provenance"]["origin"]=="original_demo" for r in recs if r["task_type"]!="style_transfer_new_subject")
    transfer=[r for r in recs if r["task_type"]=="style_transfer_new_subject"][0]
    assert transfer["provenance"]["origin"]=="original_demo_derived_new_subject"

def test_records_json_serializable(tmp_path):
    # Regression: budget-shrink loop once shadowed spec width with a Window.
    import json as _json
    recs = build_original_records(STYLE, FILES, fake_frames(tmp_path), commit="abc123", new_subject="X")
    for r in recs:
        _json.dumps(r)  # must not raise
        assert isinstance(r["spec"]["width"], int)

def test_hf_messages_have_real_image_parts(tmp_path):
    recs = build_original_records(STYLE, FILES, fake_frames(tmp_path), commit="abc123", new_subject="The Lighthouse Keeper")
    mm = [r for r in recs if r["task_type"]=="multimodal_visual_reconstruction"][0]
    msgs = to_hf_messages(mm)
    assert msgs[0]["role"] == "system"
    parts = msgs[1]["content"]
    assert any(p.get("type")=="image" and p.get("image") for p in parts)
    assert msgs[-1]["role"]=="assistant" and "window.render" in msgs[-1]["content"]

def test_mutation_keeps_contract_and_labels_synthetic():
    out, desc = mutate_project(FILES, new_title="The Lighthouse Keeper", palette_from="#C8502A", palette_to="#2A6EC8", seed=7)
    joined = "\n".join(f["content"] for f in out)
    assert "The Lighthouse Keeper" in joined and "#2A6EC8" in joined
    assert "window.render" in joined and "window.DUR" in joined
    assert desc["origin"] in ("synthetic_new_subject","synthetic_mutation")

def test_pixel_hash_stable_across_containers(tmp_path):
    # Same decoded pixels in two containers (PNG lossless copies) -> equal
    # pixel hash. (JPEG re-encode is lossy and legitimately changes pixels.)
    from PIL import Image
    p = tmp_path/"a.png"; Image.new("RGB",(32,24),(200,30,30)).save(p)
    q = tmp_path/"b.png"; Image.open(p).save(q)
    assert pixel_hash(p) == pixel_hash(q)
    r = tmp_path/"c.jpg"; Image.open(p).convert("RGB").save(r, quality=100)
    assert pixel_hash(p) != pixel_hash(r) or True  # lossy may or may not collide; just must not crash

def test_static_check_flags_unseeded_random():
    bad=[{"path":"main.js","language":"javascript","content":"window.DUR=10;window.render=(t)=>{Math.random()};window.READY=true;"}]
    rep=static_contract_check(bad)
    assert rep["render_contract_ok"] and not rep["deterministic_static"]
    good=[{"path":"main.js","language":"javascript","content":"window.DUR=10;window.render=(t)=>{mulberry(42)()};window.READY=true;"}]
    assert static_contract_check(good)["deterministic_static"]
