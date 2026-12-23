import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from tqdm import tqdm

device = "cuda:0"


def load_audio(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        from math import gcd
        g = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g)
    return wav.astype(np.float32)


def run_audar_asr_v2_edge(model_id, data_manifest, data_folder, output_manifest, num_beams=4):
    """
    Arguments
    ---------
    model_id: str
        Local path of a snapshot of audarai/Audar-ASR-V2-Edge
    data_manifest: str
        Path of a data manifest under datasets/
    data_folder: str
        The path to the test set
    output_manifest: str
        The output manifest path
    num_beams: int
        Beam size (4 is the model card's benchmark setting)

    Output
    ---------
    Create an output manifest containing ground truths and predictions.
    Clips are decoded one at a time (batch size 1), mode "ar", as in the model card.
    """
    sys.path.insert(0, str(Path(model_id)))
    from gpu.runtime import GpuRuntime

    model = GpuRuntime(Path(model_id) / "weights", device=device)

    with open(data_manifest, "r") as f:
        items = [json.loads(line) for line in f]

    torch.cuda.reset_peak_memory_stats(torch.device("cuda"))
    initial_memory = torch.cuda.max_memory_allocated(torch.device("cuda")) / (1024 ** 3)
    all_inference_time = 0
    all_audio_duration = 0
    with open(output_manifest, "w") as fout:
        for count, item in enumerate(tqdm(items)):
            path = item["audio_filepath"].format(data_folder=data_folder)
            wav = load_audio(path)
            start_time = time.time()
            pred = str(model.transcribe(wav, mode="ar", num_beams=num_beams).get("text") or "").strip()
            end_time = time.time()
            if count > 4:
                all_inference_time += end_time - start_time
                all_audio_duration += item["duration"]
            metadata = {"audio_filepath": path, "text": item["text"], "pred_text": pred}
            json.dump(metadata, fout, ensure_ascii=False)
            fout.write("\n")
            fout.flush()
    peak_memory = torch.cuda.max_memory_allocated(torch.device("cuda")) / (1024 ** 3)

    print("average rtf : ", all_inference_time / all_audio_duration if all_audio_duration else "n/a")
    print("model memory : ", initial_memory)
    print("peak inference memory : ", peak_memory - initial_memory)
