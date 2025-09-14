import torch
import torch.nn as nn

class PMF(torch.nn.Module):
    def __init__(self, config, lam_u=0.3, lam_v=0.3):
        super().__init__()
        self.config = config

        self.U = nn.Parameter(torch.randn(size=(config.user_num, config.dim)))
        self.V = nn.Parameter(torch.randn(size=(config.item_num, config.dim)))

        self.lam_u = lam_u
        self.lam_v = lam_v
    
    def forward(self, overall, uid, iid):
        U_i = self.U[uid]
        V_i = self.V[iid]

        pre_r = torch.sum(U_i * V_i, dim=1).unsqueeze(1)
        Loss = overall * (overall - pre_r) ** 2
        u_reg = self.lam_u * torch.norm(U_i, p=1, dim=1) ** 2
        v_reg = self.lam_v * torch.norm(V_i, p=1, dim=1) ** 2
        return Loss + u_reg.unsqueeze(1) + v_reg.unsqueeze(1)
    
    def predict(self, uid, iid):
        U_i = self.U[uid]
        V_i = self.V[iid]

        pred = torch.sum(U_i * V_i, dim=1).unsqueeze(1)
        return pred