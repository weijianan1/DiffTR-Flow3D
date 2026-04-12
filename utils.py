import torch
import numpy as np


def compute_epe_train(est_flow, batch):
    """
    Compute EPE during training.

    Parameters
    ----------
    est_flow : torch.Tensor
        Estimated flow.
    batch : dict
        Batch dict from FluidflowDataset3D; must contain 'ground_truth'
        with occlusion mask at index 0 and ground-truth flow at index 1.

    Returns
    -------
    epe : torch.Tensor
        Mean EPE for current batch.

    """

    mask = batch["ground_truth"][0][..., 0]
    true_flow = batch["ground_truth"][1]
    error = est_flow - true_flow
    error = error[mask > 0]
    epe_per_point = torch.sqrt(torch.sum(torch.pow(error, 2.0), -1))
    epe = epe_per_point.mean()

    return epe


def compute_epe(est_flow, batch):
    """
    Compute EPE, accuracy and number of outliers.

    Note: The ACC Strict and ACC Relax definitions here include both an
    absolute EPE threshold AND a relative error threshold (logical OR).
    The paper's primary evaluation metric (used in compute_epe2) uses
    relative error only for ACC Strict/Relax.

    Parameters
    ----------
    est_flow : torch.Tensor
        Estimated flow.
    batch : dict
        Batch dict from FluidflowDataset3D; must contain 'ground_truth'
        with occlusion mask at index 0 and ground-truth flow at index 1.

    Returns
    -------
    EPE3D : float
        End point error (mean L2 distance over valid points).
    acc3d_strict : float
        Strict accuracy: fraction of points with EPE < 0.05 m OR relative error < 5%.
    acc3d_relax : float
        Relax accuracy: fraction of points with EPE < 0.10 m OR relative error < 10%.
    outlier : float
        Fraction of points with EPE > 0.3 m OR relative error > 10%.

    """

    # Extract occlusion mask
    mask = batch["ground_truth"][0].cpu().numpy()[..., 0]

    # Flow
    sf_gt = batch["ground_truth"][1].cpu().numpy()[mask > 0]
    sf_pred = est_flow.cpu().numpy()[mask > 0]

    l2_norm = np.linalg.norm(sf_gt - sf_pred, axis=-1)
    EPE3D = l2_norm.mean()

    sf_norm = np.linalg.norm(sf_gt, axis=-1)
    relative_err = l2_norm / (sf_norm + 1e-4)
    acc3d_strict = (
        (np.logical_or(l2_norm < 0.05, relative_err < 0.05)).astype(np.float64).mean()
    )
    acc3d_relax = (
        (np.logical_or(l2_norm < 0.1, relative_err < 0.1)).astype(np.float64).mean()
    )
    outlier = (np.logical_or(l2_norm > 0.3, relative_err > 0.1)).astype(np.float64).mean()

    return EPE3D, acc3d_strict, acc3d_relax, outlier

def compute_epe2(sf_pred, sf_gt, mask):
    """
    Compute EPE and evaluation metrics aligned with the paper's primary definitions.

    ACC Strict and ACC Relax are defined using relative error only (no absolute EPE
    threshold), matching Section 5.3 of the paper.

    Parameters
    ----------
    sf_pred : np.ndarray
        Predicted scene flow, shape [..., N, 3].
    sf_gt : np.ndarray
        Ground-truth scene flow, shape [..., N, 3].
    mask : np.ndarray
        Binary validity mask, shape [..., N]. Valid points have mask > 0.

    Returns
    -------
    EPE3D : float
        Mean L2 distance over valid points.
    acc3d_strict : float
        Fraction of valid points with relative error < 5%.
    acc3d_relax : float
        Fraction of valid points with relative error < 10%.
    outlier : float
        Fraction of valid points with EPE > 0.3 m OR relative error > 10%.
    """
    sf_pred = sf_pred[mask > 0]
    sf_gt = sf_gt[mask > 0]

    l2_norm = np.linalg.norm(sf_gt - sf_pred, axis=-1)
    EPE3D = l2_norm.mean()

    sf_norm = np.linalg.norm(sf_gt, axis=-1)
    relative_err = l2_norm / (sf_norm + 1e-4)

    acc3d_strict = (
        (relative_err < 0.05).astype(np.float64).mean()
    )

    acc3d_relax = (
        (relative_err < 0.1).astype(np.float64).mean()
    )
    outlier = (np.logical_or(l2_norm > 0.3, relative_err > 0.1)).astype(np.float64).mean()

    return EPE3D, acc3d_strict, acc3d_relax, outlier


def compute_rmse_train(est_flow, batch):
    """
    Compute RMSE loss terms during training.

    Parameters
    ----------
    est_flow : torch.Tensor
        Estimated flow.
    batch : dict
        Batch dict from FluidflowDataset3D; must contain 'ground_truth'
        with occlusion mask at index 0 and ground-truth flow at index 1.

    Returns
    -------
    rmse1 : torch.Tensor
        Mean per-point squared error (halved).
    rmse2 : torch.Tensor
        Mean of per-point RMS values.

    """

    mask = batch["ground_truth"][0][..., 0]
    true_flow = batch["ground_truth"][1]
    error = est_flow - true_flow
    error = error[mask > 0]
    rmse_per_point = torch.sum(torch.pow(error, 2.0), -1) / 2.0
    rmse1 = rmse_per_point.mean()
    rmse2 = torch.sqrt(rmse_per_point.mean(dim=1))

    return rmse1, rmse2.mean()


def compute_rmse(est_flow, batch):
    """
    Compute RMSE loss terms from a batch dict.

    Parameters
    ----------
    est_flow : torch.Tensor
        Estimated flow.
    batch : dict
        Batch dict from FluidflowDataset3D; must contain 'ground_truth'
        with occlusion mask at index 0 and ground-truth flow at index 1.

    Returns
    -------
    rmse1 : float
        Mean per-point squared error (halved) over valid points.
    rmse2 : float
        Mean of per-point RMS values over valid points.

    """

    # Extract occlusion mask
    mask = batch["ground_truth"][0].cpu().numpy()[..., 0]

    # Flow
    sf_gt = batch["ground_truth"][1].cpu().numpy()[mask > 0]
    sf_pred = est_flow.cpu().numpy()[mask > 0]

    #
    # l2_norm = np.linalg.norm(sf_gt - sf_pred, axis=-1)
    # EPE3D = l2_norm.mean()

    rmse_per_point = np.sum(np.power(sf_gt - sf_pred, 2.0), -1) / 2.0
    rmse1 = rmse_per_point.mean()
    rmse2 = np.sqrt(np.mean(rmse_per_point, axis =1))

    return rmse1, np.mean(rmse2)


