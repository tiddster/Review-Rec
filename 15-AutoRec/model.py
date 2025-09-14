import torch
import torch.nn as nn
import torch.nn.functional as F

class AutoRec(torch.nn.Module):
    def __init__(self, config, lam=0.3):
        super().__init__()
        self.config = config

        item_num = config.item_num
        hidden_units = config.hidden_units

        self.W = nn.Parameter(torch.randn(hidden_units, item_num))
        self.b_w = nn.Parameter(torch.randn(hidden_units))

        self.sigmoid = nn.Sigmoid()

        self.V = nn.Parameter(torch.randn(item_num, hidden_units))
        self.b_v = nn.Parameter(torch.randn(item_num))

        self.lam = lam
    
    def forward(self, R, RM):

        encoder_out = F.linear(R, self.W, self.b_w)
        sig_out = self.sigmoid(encoder_out)
        out = F.linear(sig_out, self.V, self.b_v) * RM

        w_reg = torch.norm(self.W, p=1, dim=0) ** 2
        v_reg = torch.norm(self.V, p=1, dim=1) ** 2

        return (R - out) ** 2 + self.lam / 2 * (w_reg + v_reg)
    
    def predict(self, R, RM):
        encoder_out = F.linear(R, self.W, self.b_w)
        sig_out = self.sigmoid(encoder_out)
        out = F.linear(sig_out, self.V, self.b_v)
        return out * RM