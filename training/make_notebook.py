"""Generate training/colab.ipynb (Colab-ready train+merge+export+validate)."""
import json
from pathlib import Path

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}

cells = [
    md("# Lemo-Opuscar Qwen4-35B-A3B SFT — train, merge, export GGUF\n"
       "\n"
       "Produces a **standalone merged** fine-tuned multimodal model (never adapter-only):\n"
       "Unsloth FastVisionModel SFT (safetensors) → merge → llama.cpp GGUF quants + mmproj → validated load tests.\n"
       "\n"
       "**Hardware (measured, see reports/training_strategy.md):** checkpoint is 113.6GB bf16 "
       "(LM+vision+MTP ~72.6GB + PLE engram 41.0GB frozen). Practical: A100-80GB/H100 (4-bit LoRA) or multi-GPU. "
       "A100-40GB needs `--load-in-4bit` and engram-on-CPU care — the preflight in cell 8 fails loudly if residency is wrong. "
       "This notebook's gates (probe + dry-run + freeze asserts) must pass before training."),
    code("# 1) Install (pin what the probe verifies; unsloth main today has qwen4exp/qwen4_moe support)\n"
         "!pip install -q unsloth transformers peft accelerate datasets gguf huggingface_hub bitsandbytes\n"
         "import unsloth, transformers, torch\n"
         "print('unsloth', unsloth.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)\n"
         "print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE — training impossible here')"),
    code("# 1a) GOOGLE DRIVE AUTO-MOUNT (Colab Pro: persistent storage for model/runs/exports)\n"
         "# First time only: browser e ekta 'Allow access' click lagte pare (Google security), tarpor automatic.\n"
         "import os\n"
         "if not os.path.exists('/content/drive/MyDrive'):\n"
         "    from google.colab import drive\n"
         "    drive.mount('/content/drive', force_remount=False)\n"
         "WORK = '/content/drive/MyDrive/lemo-qwen4-work'\n"
         "os.makedirs(WORK + '/runs', exist_ok=True); os.makedirs(WORK + '/final_model', exist_ok=True)\n"
         "os.makedirs(WORK + '/base-bf16', exist_ok=True)\n"
         "print('Drive ok:', WORK, os.path.exists(WORK))"),
    code("# 1b) HF AUTH — permanent storage. Token from Colab Secrets (never hardcoded/printed).\n"
         "from google.colab import userdata\n"
         "from huggingface_hub import login\n"
         "_tok = userdata.get('HF_TOKEN')\n"
         "assert _tok, 'Set Colab Secret HF_TOKEN first (key icon -> HF_TOKEN)'\n"
         "login(token=_tok, add_to_git_credential=False)\n"
         "from huggingface_hub import HfApi; _api = HfApi(token=_tok)\n"
         "print('HF user:', _api.whoami()['name'])  # token itself never printed"),
    code("# 1c) STORAGE PREFLIGHT + symlinks: big artifacts on Drive (persistent), workspace local (fast).\n"
         "import shutil, os\n"
         "local_free = shutil.disk_usage('/content').free\n"
         "drive_free = shutil.disk_usage(WORK).free\n"
         "print(f'local free: {local_free/1e9:.0f} GB | Drive free: {drive_free/1e9:.0f} GB (Drive quota: Pro/Workspace planning)')\n"
         "assert local_free > 30e9, 'need >30GB local for dataset build (films+frames); free Colab space or mount bigger runtime'\n"
         "if drive_free < 160e9:\n"
         "    print('WARNING: Drive free <160GB — BF16 (113.6GB) may not fit; free space or use Workflow A (Q8 59.4GB)')\n"
         "# PROJECT cwd-te symlink: runs/, final_model/, base-bf16/ -> Drive (porer shob cell unchanged thakbe)\n"
         "for link, target in [('runs', WORK + '/runs'), ('final_model', WORK + '/final_model'), ('base-bf16', WORK + '/base-bf16')]:\n"
         "    if not os.path.lexists(link):\n"
         "        os.symlink(target, link); print('linked', link, '->', target)"),
    code("# 2) Get THIS project (code only — dataset is NOT in git; see 2b). Replace YOUR_GITHUB_USERNAME.\n"
         "# You only upload THIS notebook to Colab; everything else downloads from the internet.\n"
         "REPO_URL = 'https://github.com/YOUR_GITHUB_USERNAME/lemo-multimodal-dataset.git'  # <-- EDIT ME\n"
         "!git clone $REPO_URL /content/lemo-multimodal-dataset\n"
         "PROJECT = '/content/lemo-multimodal-dataset'\n"
         "import os, sys; os.chdir(PROJECT); sys.path.insert(0, PROJECT); sys.path.insert(0, PROJECT + '/training')"),
    code("# 2b) DATASET BOOTSTRAP — two options:\n"
         "# (A) Preferred if already published: from your private HF dataset repo (token from cell 1b):\n"
         "#     from huggingface_hub import snapshot_download\n"
         "#     snapshot_download('YOUR_USER/Qwen4-35B-A3B-OurFinetune-dataset', repo_type='dataset', local_dir='data/hf_export', token=_tok)\n"
         "#     (then also fetch validated records + training_images the same way if published together)\n"
         "# (B) Self-build from PUBLIC sources (no token needed): clones lemomo-opuscar, downloads the 99\n"
         "#     original films from GitHub Releases, extracts 1FPS frames+audio, builds records. ~1-2h.\n"
         "import os.path\n"
         "if not os.path.exists('data/hf_export/train_raw.jsonl'):\n"
         "    print('building dataset from public upstream (this takes a while)...')\n"
         "    !python scripts/build_dataset.py --all\n"
         "assert os.path.exists('data/hf_export/train_raw.jsonl'), 'dataset missing — see options A/B above'"),
    code("# 3) GATE: architecture support probe + WORKFLOW DECISION (A=Q8 GGUF text-only, B=safetensors multimodal, C=hybrid only if proven)\n"
         "!python training/unsloth_probe.py\n"
         "!python training/workflow_probe.py --load-test\n"
         "!python training/tensor_inventory.py --out reports/tensor_inventory.json"),
    code("# 3b) WORKFLOW B ONLY: download BF16 safetensors (vision weights exist ONLY here; 113.6GB).\n"
         "# Workflow A (text stage) skips this entirely — Q8_0 GGUF (59.4GB) is enough for LM LoRA.\n"
         "# Do NOT convert Q8->BF16 and pretend precision was recovered.\n"
         "from huggingface_hub import snapshot_download\n"
         "snapshot_download('OpenUncensored/Qwen4-35B-A3B-Uncensored', local_dir='base-bf16')  # via symlink -> Drive; resumable; ~113.6GB"),
    code("# 4) GATE: dataset + processor smoke (data path, no model load)\n"
         "!python scripts/check_export.py\n"
         "!python scripts/processor_smoke.py"),
    code("# 5) GATE: trainer dry-run on 2 records (collator alignment vs checkpoint processor)\n"
         "!python training/train_sft.py --dry-run --dataset data/hf_export/train_raw.jsonl --max-records 2"),
    md("## Training\n"
       "Defaults: vision tower + engram frozen, merger frozen, LoRA r32 on LM, reasoning_effort=off, "
       "save adapter then **merge to standalone HF checkpoint** (`merged_hf/`). "
       "Records are long (complete code); `--max-len` drops over-long records with a logged count — "
       "choose consciously (32768 keeps most shorter records; complete-code records for big demos exceed it). "
       "Memory preflight prints trainable/frozen counts and refuses engram-trainable configs."),
    code("# 6) TRAIN (edit flags to your GPU; A100-80GB/H100 recommended)\n"
         "# Workflow B (multimodal, default): safetensors + FastVisionModel, periodic checkpoints saved (--save-steps)\n"
         "!python training/train_sft.py --dataset data/hf_export/train_raw.jsonl --model base-bf16 \\\n"
         "    --out runs/sft1 --load-in-4bit --epochs 2 --max-len 32768 --lr 1e-4 --save-steps 200\n"
         "# Workflow A (OPTIONAL text-only pre-stage from Q8_0 GGUF, NO vision training):\n"
         "# !python training/train_sft.py --backend gguf --model OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF \\\n"
         "#     --dataset data/hf_export/train_raw.jsonl --out runs/sftA --epochs 1 --max-len 16384\n"
         "# After any interruption: upload latest runs/sft1/trainer/checkpoint-* to HF (cell 11b), then resume with --resume-from <dir>"),
    code("# 7) Verify merged checkpoint integrity (engram tensors present, manifest sane)\n"
         "import json; m=json.load(open('runs/sft1/training_manifest.json')); print(json.dumps(m, indent=2)[:2000])\n"
         "assert m['merged'] == 'merged_hf' and m['merged_engram_count'] > 0, 'adapter-only or engram lost!'"),
    code("# 8) Build llama.cpp (pinned master that registers Qwen4MoeForConditionalGeneration as qwen4exp)\n"
         "!git clone https://github.com/ggml-org/llama.cpp /content/llama.cpp && cd /content/llama.cpp && git checkout db5c8a04f6c143eab10a606a52c8ed47a45b74de\n"
         "!cmake /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=ON\n"
         "!cmake --build /content/llama.cpp/build --config Release -j --target llama-cli llama-mtmd-cli llama-server llama-quantize llama-gguf-split llama-imatrix"),
    code("# 9) EXPORT: BF16 master + mmproj (same checkpoint) + quants Q8_0/Q6_K/Q5_K_M/Q4_K_M\n"
         "!python training/export_gguf.py --merged runs/sft1/merged_hf --llama-cpp /content/llama.cpp \\\n"
         "    --out final_model --variants Q8_0 Q6_K Q5_K_M Q4_K_M --ple-only"),
    code("# 10) OPTIONAL imatrix PTQ calibration from OUR dataset distribution (text-only tooling limit)\n"
         "!python training/imatrix_build.py --records data/hf_export/train_raw.jsonl --out calib.txt --max-chars 20000000\n"
         "# !/content/llama.cpp/build/bin/llama-imatrix -m final_model/model-BF16.gguf -f calib.txt --output-file final_model/imatrix.gguf\n"
         "# re-quantize low-bit variants with: llama-quantize --imatrix final_model/imatrix.gguf final_model/model-BF16.gguf final_model/model-Q4_K_M.gguf Q4_K_M"),
    code("# 11) VALIDATE every package + REAL load tests (text and image, CPU offload engram like production)\n"
         "import glob; files = sorted(glob.glob('final_model/model-*.gguf')) + sorted(glob.glob('final_model/mmproj*.gguf'))\n"
         "print(files)\n"
         "!python training/validate_export.py final_model/model-Q8_0.gguf final_model/model-Q6_K.gguf final_model/model-Q5_K_M.gguf final_model/model-Q4_K_M.gguf \\\n"
         "    --llama-cli /content/llama.cpp/build/bin/llama-cli --llama-mtmd-cli /content/llama.cpp/build/bin/llama-mtmd-cli \\\n"
         "    --mmproj final_model/mmproj-BF16.gguf --image data/training_images/woodcut/frame_000010.jpg"),
    code("# 11) QUANT MATRIX: every supported type down to 1-bit-class, gated per variant (PASS/EXPERIMENTAL/FAILED)\n"
         "!python training/quant_matrix.py --bf16 final_model/model-BF16.gguf --llama-cpp /content/llama.cpp \\\n"
         "    --out final_model --imatrix final_model/imatrix.gguf --with-images --mmproj final_model/mmproj-BF16.gguf \\\n"
         "    --image data/training_images/woodcut/frame_000010.jpg\n"
         "# EXPERIMENTAL (<=2-bit-class or engram<4bpw) variants are labeled as such in quant_matrix.md — never advertised as usable releases."),
    code("# 11b) PUBLISH to HF (permanent canonical storage, private by default, resumable, SHA-verified)\n"
         "# Separate repos: merged checkpoint / GGUF releases / dataset+metadata. NEVER delete a verified checkpoint.\n"
         "HF_USER = _api.whoami()['name']\n"
         "!python training/hf_publish.py --local-dir runs/sft1/merged_hf --repo-id $HF_USER/Qwen4-35B-A3B-OurFinetune-merged-hf\n"
         "!python training/hf_publish.py --local-dir final_model --repo-id $HF_USER/Qwen4-35B-A3B-OurFinetune-GGUF \\\n"
         "    --commit-message 'quantization matrix + mmproj + SHA256SUMS'\n"
         "# Dataset repo ONLY if licensing permits redistribution (docs CC-BY-NC; films CC-BY-4.0 w/ exclusions):\n"
         "# !python training/hf_publish.py --local-dir data/hf_export --repo-id $HF_USER/Qwen4-35B-A3B-OurFinetune-dataset --repo-type dataset"),
    md("## Deliverables checklist (do not skip)\n"
       "- [ ] `runs/sft1/merged_hf/` standalone checkpoint (engram tensors present)\n"
       "- [ ] `final_model/model-Q8_0.gguf`, `model-Q6_K.gguf`, `model-Q5_K_M.gguf`, `model-Q4_K_M.gguf`\n"
       "- [ ] `final_model/mmproj-BF16.gguf` exported from the SAME merged checkpoint\n"
       "- [ ] `final_model/export_manifest.json` + `reports/export_validation.json` (load tests ran, not skipped)\n"
       "- [ ] `final_model/quant_matrix.md` — every candidate PASS/EXPERIMENTAL/FAILED with bpw + engram type\n"
       "- [ ] HF repos pushed + verified (merged-hf, GGUF; dataset only if licensing permits), SHA256SUMS uploaded\n"
       "- [ ] Periodic trainer checkpoints uploaded during training; resume tested\n"
       "- [ ] Inference: `llama-server -m final_model/model-Q8_0.gguf --mmproj final_model/mmproj-BF16.gguf --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`\n"
       "\n"
       "If the merger was frozen during training, verify merger tensors are hash-identical to base "
       "before calling the stock mmproj compatible — otherwise export the trained merger with `--mmproj` (step 9 does this from the merged checkpoint)."),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("colab.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, f"({len(cells)} cells)")
