import torch

def sceneflow_loss_func(flow_preds, flow_gt,
                   gamma=0.9,
                   **kwargs,
                   ):
    """
    Implements the robust regression loss from Eq. 12:
        L = sum_i gamma^(K-i) * mean( (||D_est^i - D_gt||_1 + epsilon)^q )
    where epsilon=0.01 and q=0.4, as described in Section 4.3 of the paper.

    Parameters
    ----------
    flow_preds : list of torch.Tensor
        List of K predicted flow tensors, each of shape [B, 3, N].
        Intermediate predictions (if any) are weighted by gamma.
    flow_gt : torch.Tensor
        Ground-truth scene flow of shape [B, 3, N].
    gamma : float
        Exponential decay weight for intermediate predictions.

    Returns
    -------
    flow_loss : torch.Tensor
        Weighted sum of per-prediction losses.
    metrics : dict
        EPE and EPE-threshold-based accuracy metrics computed on the
        final prediction (used for monitoring training progress only;
        the paper's primary ACC Strict/Relax metrics use relative error).
    """
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    for i in range(n_predictions):

        diff = (flow_preds[i] - flow_gt).abs() # [B, 2, N]
        epe_l1 = torch.pow(diff.sum(dim=1) + 0.01, 0.4).mean(dim=-1)

        i_weight = gamma ** (n_predictions - i - 1)
        flow_loss += i_weight * epe_l1

    # compute endpoint error
    diff = (flow_preds[-1] - flow_gt).abs()
    epe3d_map = torch.sqrt(torch.sum(diff ** 2, dim=1)) # [B, N]
    epe3d_bat = epe3d_map.mean(dim=1)

    # Training monitoring only: EPE < 5 cm threshold (not the paper's primary ACC Strict metric,
    # which uses relative error < 5%; see compute_epe2 in utils.py)
    acc5_3d_map = (epe3d_map < 0.05).float() * 1.
    acc5_3d_bat = acc5_3d_map.mean(dim=1)

    # Training monitoring only: EPE < 10 cm threshold (not the paper's primary ACC Relax metric)
    acc10_3d_map = (epe3d_map < 0.10).float() * 1.
    acc10_3d_bat = acc10_3d_map.mean(dim=1)

    # EPE > 30 cm component of the outlier criterion
    outlier_3d_map = (epe3d_map > 0.30).float() * 1.
    outlier_3d_bat = outlier_3d_map.mean(dim=1)

    metrics = {
        'epe3d': epe3d_bat.mean().item(),
        'acc3d_5cm':acc5_3d_bat.mean().item(),
        'acc3d_10cm':acc10_3d_bat.mean().item(),
        'outlier_30cm':outlier_3d_bat.mean().item(),
    }

    return flow_loss, metrics

