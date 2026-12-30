# Copyright 2026 Collabo Tech Ltd
# SPDX-License-Identifier: Apache-2.0
"""Runner for the Open Universal Arabic ASR Leaderboard (same interface as the other runners in ``models/``).

Model: https://huggingface.co/collabo-tech/Lansy-ASR-Arabic-v1, weights pinned to the release tag ``leaderboard-v1``.
Requirements: ``pip install lansy-asr==0.1.0`` (the model's inference package, Apache-2.0; no other toolkit).
The weights are gated with automatic approval: accept the license once on the model page (access is granted at
once), then run ``hf auth login`` or set ``HF_TOKEN``. The runner downloads the weights itself (about 3 GB).

Decoding: greedy RNN-T with blank penalty 0.5 and at most 3 symbols per frame (both from config.json), no language
model. Output is the raw model text: numbers are written as words, English words stay in Latin script.
Defaults (batch size 8, float32) are the settings of the published numbers; ``precision="bf16"`` runs the encoder
under bfloat16 autocast on GPUs with native bf16 (Ampere and newer) and can change a few outputs.
Clips up to 45 s are decoded in one pass (the longest clip in the leaderboard test sets is 43 s).
"""

import json
import time

import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm

from lansy_asr import LansyASR
from lansy_asr.audio import load_audio

device = "cuda:0" if torch.cuda.is_available() else "cpu"
REVISION = "leaderboard-v1"  # release tag on the Hub; pinned for reproducibility


def run_lansy_asr_arabic(
    model_id, data_manifest, data_folder, output_manifest, batch_size=8, revision=REVISION, precision="fp32"
):
    """
    Arguments
    ---------
    model_id: str
        collabo-tech/Lansy-ASR-Arabic-v1
    data_manifest: str
        Path of a data manifest under datasets/
    data_folder: str
        The path to the test set
    output_manifest: str
        The output manifest path
    batch_size: int
        Number of clips decoded together (clips are sorted by duration)
    revision: str
        Model revision (tag) on the Hugging Face Hub
    precision: str
        "fp32" (default, as in the published numbers) or "bf16" (encoder under bfloat16 autocast; GPUs with native
        bf16 only)

    Output
    ---------
    Create an output manifest containing ground truths and predictions
    """
    local_dir = snapshot_download(model_id, revision=revision)
    model = LansyASR.from_pretrained(local_dir, device=device)
    on_cuda = device.startswith("cuda")
    if precision not in ("fp32", "bf16"):
        raise ValueError(f"precision must be 'fp32' or 'bf16', got {precision!r}")

    with open(data_manifest, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    order = sorted(range(len(items)), key=lambda i: items[i]["duration"])
    preds = [None] * len(items)

    if on_cuda:
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        initial_memory = torch.cuda.max_memory_allocated(torch.device(device)) / (1024 ** 3)
    all_inference_time = 0
    all_audio_duration = 0
    for count, start in enumerate(tqdm(range(0, len(order), batch_size))):
        idx = order[start:start + batch_size]
        wavs = [load_audio(items[i]["audio_filepath"].format(data_folder=data_folder)) for i in idx]

        if on_cuda:
            torch.cuda.synchronize()
        start_time = time.time()
        texts = model.transcribe(wavs, batch_size=len(wavs), precision=precision)
        if on_cuda:
            torch.cuda.synchronize()
        end_time = time.time()

        if count > 4:  # the first five batches are warm-up and are not timed
            all_inference_time += end_time - start_time
            all_audio_duration += sum(items[i]["duration"] for i in idx)
        for i, text in zip(idx, texts):
            preds[i] = text.strip()

    with open(output_manifest, "w", encoding="utf-8") as fout:
        for item, pred in zip(items, preds):
            metadata = {
                "audio_filepath": item["audio_filepath"].format(data_folder=data_folder),
                "text": item["text"],
                "pred_text": pred,
            }
            json.dump(metadata, fout, ensure_ascii=False)
            fout.write("\n")

    print("average rtf : ", all_inference_time / all_audio_duration if all_audio_duration else "n/a")
    if on_cuda:
        peak_memory = torch.cuda.max_memory_allocated(torch.device(device)) / (1024 ** 3)
        print("model memory : ", initial_memory)
        print("peak inference memory : ", peak_memory - initial_memory)
