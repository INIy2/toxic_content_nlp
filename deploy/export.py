import torch
from transformers import AutoModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType

from src.config import MODELS


class Export(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODELS / "rubert_base", attn_implementation="eager"
        )

    def forward(self, ids):
        mask = torch.zeros_like(ids[:, None, None, :], dtype=torch.float32)
        return self.model(input_ids=ids, attention_mask=mask).logits


if __name__ == "__main__":
    path = MODELS / "rubert.onnx"
    torch.onnx.export(
        Export().eval(), (torch.ones((1, 10), dtype=torch.long),), str(path),
        input_names=["ids"], output_names=["logits"], opset_version=17,
        dynamic_axes={"ids": {1: "tokens"}}, dynamo=False
    )
    # ограничиваем диапазон весов из-за насыщения на процессорах с AVX2
    quantize_dynamic(str(path), str(MODELS / "rubert-avx.onnx"),
                     weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
                     op_types_to_quantize=["MatMul", "Gather"])
