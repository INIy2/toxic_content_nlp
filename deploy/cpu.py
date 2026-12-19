import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.config import LABELS
from src.data.text import normalize


class Classifier:
    def __init__(self, path=Path("/weights")):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.net = ort.InferenceSession(str(path / "rubert-int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.calib = json.loads((path / "rubert_base_doubtful.json").read_text(encoding="utf-8"))

    def predict(self, texts):
        results = []
        for text in texts:
            ids = self.tokenizer.encode(normalize(text)).ids
            logits = self.net.run(None, {"ids": np.array([ids], dtype=np.int64)})[0][0]
            exp = np.exp((logits - logits.max()) / self.calib["temperature"])
            probs = exp / exp.sum()
            results.append(dict(label=LABELS[probs.argmax()], confidence=float(probs.max()),
                                doubtful=bool(probs.max() < self.calib["threshold"]),
                                probs=dict(zip(LABELS, probs.tolist()))))
        return results


CLASSIFIERS = {"rubert_base": Classifier}


def load_audio(data):
    import av
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    size = 0
    with av.open(io.BytesIO(data), format="ogg") as source:
        for packet in source.demux(audio=0):
            for frame in packet.decode():
                for part in resampler.resample(frame):
                    size += part.samples
                    if size > 31 * 16000:
                        raise ValueError("слишком длинная запись")
                    chunks.append(part.to_ndarray().ravel())
        chunks.extend(part.to_ndarray().ravel() for part in resampler.resample(None))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


class Transcriber:
    def __init__(self):
        from faster_whisper import WhisperModel
        self.net = WhisperModel("/whisper", device="cpu", compute_type="int8", cpu_threads=1)

    def __call__(self, audios):
        result = []
        for audio in audios:
            segments, _ = self.net.transcribe(audio, language="ru", beam_size=1, max_new_tokens=128)
            result.append("".join(segment.text for segment in segments).strip())
        return result
