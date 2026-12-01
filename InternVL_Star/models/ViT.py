import lightning as L
from huggingface_hub import PyTorchModelHubMixin
from configilm import ConfigILM
from types import SimpleNamespace


class ViT(L.LightningModule, PyTorchModelHubMixin):
    def __init__(self, config):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.model = ConfigILM.ConfigILM(self.config)

    def forward(self, x):
        return self.model(x)
