import torch
import torch.nn.functional as F

def sgns_loss(center_vec: torch.Tensor, pos_vec: torch.Tensor,
              neg_vecs: torch.Tensor) -> torch.Tensor:
    """
    Returns the scalar float64 SGNS loss.
    """
    c = center_vec.to(torch.float64)
    u_o = pos_vec.to(torch.float64)
    u_n = neg_vecs.to(torch.float64)

    pos_score = torch.dot(c, u_o)
    pos_loss = F.softplus(- pos_score)

    neg_score = torch.matmul(u_n, c)
    neg_loss = F.softplus(neg_score).sum()

    return pos_loss + neg_loss

    