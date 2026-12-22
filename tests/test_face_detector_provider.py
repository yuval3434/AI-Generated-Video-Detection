import pytest

from detectors import gend_detector

CPU, CUDA = "CPUExecutionProvider", "CUDAExecutionProvider"


class FakeRetinaFace:
    def __init__(self, model_file, providers):
        self.providers = providers

    def prepare(self, **kwargs):
        pass


@pytest.mark.parametrize("gpu, available, expected, warns", [
    (True, [CUDA, CPU], [CUDA, CPU], False),
    (True, [CPU], [CPU], True),  # the CPU onnxruntime replaced onnxruntime-gpu
    (False, [CPU], [CPU], False),  # Mac or no NVIDIA GPU
])
def test_warns_only_when_the_gpu_is_not_used(monkeypatch, capsys, gpu, available, expected, warns):
    monkeypatch.setattr(gend_detector, "hf_hub_download", lambda **kwargs: "det.onnx")
    monkeypatch.setattr(gend_detector, "RetinaFace", FakeRetinaFace)
    monkeypatch.setattr(gend_detector.torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setattr(gend_detector.onnxruntime, "get_available_providers", lambda: available)
    assert gend_detector.load_face_detector().providers == expected
    output = capsys.readouterr().out
    assert ("README" in output) == warns
    assert output.count("\n") == int(warns)
