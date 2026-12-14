import hashlib
from lemo_dataset.provenance import sha256_file, classify_path, VOICE_EXCLUDED_SLUGS

def test_sha256_known_vector(tmp_path):
    p = tmp_path / "x.txt"; p.write_bytes(b"abc")
    assert sha256_file(p) == hashlib.sha256(b"abc").hexdigest()

def test_code_is_mit_commercial_ok():
    d = classify_path("styles/woodcut/demo/main.js")
    assert d.spdx == "MIT" and d.commercial and d.research

def test_docs_are_nc_not_commercial():
    d = classify_path("styles/woodcut/STYLE.md")
    assert d.spdx == "CC-BY-NC-4.0" and d.research and not d.commercial

def test_film_still_is_cc_by():
    d = classify_path("styles/woodcut/poster.jpg")
    assert d.spdx == "CC-BY-4.0"

def test_clawd_excluded_from_both_profiles():
    d = classify_path("styles/living-screencast/demo/clawd.js", text_hint="Clawd character")
    assert not d.research and not d.commercial and "clawd_no_license" in d.flags

def test_voice_excluded_slugs_exact():
    assert VOICE_EXCLUDED_SLUGS == {"chalkboard","circuit-board","desktop-flythrough",
        "isometric-picture-book","printed-long-take","news-package"}
