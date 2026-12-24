"""Makes the networks that tests/network.rs runs. Needs torch, onnx and onnxscript."""

from pathlib import Path

import onnx
import torch


def anonymous(model):
    """The exporter notes the full path of this file. Keep a harmless note, for a test."""
    for node in model.graph.node:
        node.ClearField("metadata_props")
        node.doc_string = "from networks.py"
        node.metadata_props.add(key="source", value="networks.py")
    for part in (model.graph, *model.graph.value_info, *model.graph.input, *model.graph.output):
        part.ClearField("metadata_props")
    model.ClearField("metadata_props")
    model.doc_string = "networks.py"
    return model


class Change(torch.nn.Module):
    """For each symbol, from bars x (x, y): the newest x minus the oldest x, plus 10 times y."""

    def forward(self, values):
        return values[:, -1, 0] - values[:, 0, 0] + 10 * values[:, -1, 1]


class AboveMean(torch.nn.Module):
    """All symbols at once: 2 times x, minus the mean over the symbols that take part."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Linear(1, 1, bias=False)
        self.scale.weight.data.fill_(2.0)

    def forward(self, values, mask):
        scaled = self.scale(values)[..., 0]
        there = mask.float()
        return scaled - (scaled * there).sum(1, keepdim=True) / there.sum(1, keepdim=True)


class Mixed(torch.nn.Module):
    """Wrong on purpose: compares symbols although it takes them one by one."""

    def forward(self, values):
        return values[:, 0] - values.mean()


if __name__ == "__main__":
    folder, values = Path(__file__).parent, torch.randn(3, 1)
    for name, module, inputs in (
        ("change", Change(), (torch.randn(3, 3, 2),)),
        ("above-mean", AboveMean(), (values[None], torch.ones(1, 3, dtype=torch.bool))),
        ("mixed", Mixed(), (values,)),
    ):
        program = torch.onnx.export(module, inputs, dynamo=True, opset_version=18)
        onnx.save(anonymous(program.model_proto), folder / f"{name}.onnx")
