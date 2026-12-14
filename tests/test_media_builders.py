import shutil, subprocess
import pytest
from lemo_dataset.media import probe_video, extract_frames_1fps, extract_audio

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")

@pytest.fixture(scope="module")
def sample_video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "sample.mp4"
    subprocess.run(["ffmpeg","-y","-v","error","-f","lavfi","-i","testsrc2=size=320x180:rate=24:duration=3",
                    "-f","lavfi","-i","sine=frequency=440:duration=3","-c:v","libx264","-pix_fmt","yuv420p",
                    "-c:a","aac","-shortest",str(p)], check=True)
    return p

def test_probe_video(sample_video):
    info = probe_video(sample_video)
    assert info["duration_sec"] == pytest.approx(3.0, abs=0.6)
    assert info["width"] == 320 and info["height"] == 180
    assert info["has_audio"]

def test_extract_frames_1fps_timestamps(sample_video, tmp_path):
    frames = extract_frames_1fps(sample_video, tmp_path/"frames", slug="sample")
    assert 2 <= len(frames) <= 4
    ts = [f["timestamp_sec"] for f in frames]
    assert ts == sorted(ts) and ts[0] == pytest.approx(0.0, abs=0.01)
    for f in frames:
        assert (tmp_path/"frames"/f["image_path"]).exists() if not f["image_path"].startswith("/") else True

def test_extract_audio(sample_video, tmp_path):
    out = extract_audio(sample_video, tmp_path/"audio.wav")
    assert out.exists() and out.stat().st_size > 1000
