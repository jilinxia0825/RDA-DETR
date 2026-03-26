import torch
import torch.nn as nn
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import RegNetModel
from ..builder import ROTATED_BACKBONES

@ROTATED_BACKBONES.register_module()
class RegNet02(nn.Module):
    def __init__(self, return_idx=[0, 1, 2, 3]):
        super(RegNet02, self).__init__()
        self.model = RegNetModel.from_pretrained("facebook/regnet-y-040")
        self.return_idx = return_idx


    def forward(self, x):
        
        outputs = self.model(x, output_hidden_states=True)
        x = outputs.hidden_states[2:5]

        return x