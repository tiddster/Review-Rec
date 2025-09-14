import torch
import torch.nn as nn
import torch.nn.functional as F

class NADE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        batch_size = config.batch_size
        item_num = config.item_num
        user_num = config.user_num
        hidden_units = config.hidden_units

        self.V = nn.Parameter(torch.randn(batch_size, hidden_units))
        self.b_v = nn.Parameter(torch.randn(batch_size))

        self.W = nn.Parameter(torch.randn(hidden_units, batch_size))
        self.b_w = nn.Parameter(torch.randn(hidden_units))

        self.sigmoid = nn.Sigmoid()
    
    def forward(self, R, RM):
        """
        R：[b, item_num]
        """
        b, num = R.shape

        a = self.b_w.unsqueeze(1).repeat(1,num)
        #print(a.shape)

        preds = []
        for i in range(b):
            # [1, num]
            R_colunm = R[i, :]
            # [h, num]
            h_i = torch.sigmoid(a)
            
            # [1, h] @ [h, num] = [1, num]
            r_h = torch.sigmoid(self.V[i] @ h_i + self.b_w[i]) * 5
            preds.append(r_h.unsqueeze(0))
            # [h, 1] @ [1, b]
            a += self.W[:, i].unsqueeze(1) * R_colunm.unsqueeze(0)

        preds = torch.cat(preds, dim=0) * RM

        return preds