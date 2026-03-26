# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..builder import ROTATED_BBOX_ASSIGNERS
from ..match_costs import build_match_cost
from mmdet.core.bbox.assigners.assign_result import AssignResult
from mmdet.core.bbox.assigners.base_assigner import BaseAssigner
from mmrotate.core.bbox.iou_calculators.rotate_iou2d_calculator import rbbox_overlaps
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

def bbox_cxcywh_to_xyxy(bbox):
    """Convert bbox coordinates from (cx, cy, w, h) to (x1, y1, x2, y2).

    Args:
        bbox (Tensor): Shape (n, 4) for bboxes.

    Returns:
        Tensor: Converted bboxes.
    """
    cx, cy, w, h = bbox.split((1, 1, 1, 1), dim=-1)
    bbox_new = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.cat(bbox_new, dim=-1)

def obb2xyxy(rbboxes):
    w = rbboxes[:, 2::5]
    h = rbboxes[:, 3::5]
    a = rbboxes[:, 4::5].detach()
    cosa = torch.cos(a).abs()
    sina = torch.sin(a).abs()
    hbbox_w = cosa * w + sina * h
    hbbox_h = sina * w + cosa * h
    dx = rbboxes[..., 0]
    dy = rbboxes[..., 1]
    dw = hbbox_w.reshape(-1)
    dh = hbbox_h.reshape(-1)
    x1 = dx - dw / 2
    y1 = dy - dh / 2
    x2 = dx + dw / 2
    y2 = dy + dh / 2
    return torch.stack((x1, y1, x2, y2), -1)


@ROTATED_BBOX_ASSIGNERS.register_module()
class RotatedRTDETRHungarianAssigner(BaseAssigner):
    """Computes one-to-one matching between predictions and ground truth.

    This class computes an assignment between the targets and the predictions
    based on the costs. The costs are weighted sum of three components:
    classification cost, regression L1 cost and regression iou cost. The
    targets don't include the no_object, so generally there are more
    predictions than targets. After the one-to-one matching, the un-matched
    are treated as backgrounds. Thus each query prediction will be assigned
    with `0` or a positive integer indicating the ground truth index:

    - 0: negative sample, no assigned gt
    - positive integer: positive sample, index (1-based) of assigned gt

    Args:
        cls_weight (int | float, optional): The scale factor for classification
            cost. Default 1.0.
        bbox_weight (int | float, optional): The scale factor for regression
            L1 cost. Default 1.0.
        iou_weight (int | float, optional): The scale factor for regression
            iou cost. Default 1.0.
        iou_calculator (dict | optional): The config for the iou calculation.
            Default type `BboxOverlaps2D`.
        iou_mode (str | optional): "iou" (intersection over union), "iof"
                (intersection over foreground), or "giou" (generalized
                intersection over union). Default "giou".
    """

    def __init__(self,
                 cls_cost=dict(type='ClassificationCost', weight=1.),
                 reg_cost=dict(type='BBoxL1Cost', weight=1.0),
                 iou_cost=dict(type='IoUCost', iou_mode='giou', weight=1.0),
                 angle_cost= None): #dict(type='SmoothL1Cost', weight=2.0)

        self.cls_cost = build_match_cost(cls_cost)
        self.reg_cost = build_match_cost(reg_cost)
        self.iou_cost = build_match_cost(iou_cost)

        if angle_cost is not None:
            self.angle_cost = build_match_cost(angle_cost)
        else:
            self.angle_cost = None



    def assign(self,
               bbox_pred,
               cls_pred,
               angles_encode_pred,
               gt_bboxes,
               gt_angles_encode,
               gt_labels,
               img_meta,
               gt_bboxes_ignore=None,
               angle_coder=None,
               angle_dual_optimi=True,
               eps=1e-7):
        """Computes one-to-one matching based on the weighted costs.

        This method assign each query prediction to a ground truth or
        background. The `assigned_gt_inds` with -1 means don't care,
        0 means negative sample, and positive number is the index (1-based)
        of assigned gt.
        The assignment is done in the following steps, the order matters.

        1. assign every prediction to -1
        2. compute the weighted costs
        3. do Hungarian matching on CPU based on the costs
        4. assign all to 0 (background) first, then for each matched pair
           between predictions and gts, treat this prediction as foreground
           and assign the corresponding gt index (plus 1) to it.

        Args:
            bbox_pred (Tensor): Predicted boxes with normalized coordinates
                (cx, cy, w, h), which are all in range [0, 1]. Shape
                [num_query, 4].
            cls_pred (Tensor): Predicted classification logits, shape
                [num_query, num_class].
            gt_bboxes (Tensor): Ground truth boxes with unnormalized
                coordinates (x1, y1, x2, y2). Shape [num_gt, 4].
            gt_labels (Tensor): Label of `gt_bboxes`, shape (num_gt,).
            img_meta (dict): Meta information for current image.
            gt_bboxes_ignore (Tensor, optional): Ground truth bboxes that are
                labelled as `ignored`. Default None.
            eps (int | float, optional): A value added to the denominator for
                numerical stability. Default 1e-7.

        Returns:
            :obj:`AssignResult`: The assigned result.
        """
        assert gt_bboxes_ignore is None, \
            'Only case when gt_bboxes_ignore is None is supported.'

        num_gts, num_bboxes = gt_bboxes.size(0), bbox_pred.size(0)

        # 1. assign -1 by default
        assigned_gt_inds = bbox_pred.new_full((num_bboxes, ),
                                              -1,
                                              dtype=torch.long)
        assigned_labels = bbox_pred.new_full((num_bboxes, ),
                                             -1,
                                             dtype=torch.long)
        if num_gts == 0 or num_bboxes == 0:
            # No ground truth or boxes, return empty assignment
            if num_gts == 0:
                # No ground truth, assign all to background
                assigned_gt_inds[:] = 0
            return AssignResult(
                num_gts, assigned_gt_inds, None, labels=assigned_labels)
        img_h, img_w, _ = img_meta['img_shape']
        # factor = gt_bboxes.new_tensor([img_w, img_h, img_w,
        #                                img_h]).unsqueeze(0)
        factor = gt_bboxes.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)

        # 2. compute the weighted costs

        # classification and bboxcost.
        cls_cost = self.cls_cost(cls_pred, gt_labels)
        # regression L1 cost
        normalize_gt_rbboxes = gt_bboxes / factor
        reg_cost = self.reg_cost(bbox_pred, normalize_gt_rbboxes)

        if angle_dual_optimi:
            iou_cost_name = type(self.iou_cost).__name__
            if iou_cost_name not in ['IoUCost', 'RotatedIoUCost', 'GaussianIoUCost']:
                raise ValueError(
                    f"iou_cost 必须为'RotatedIoUCost'或'GaussianIoUCost'，但当前类型为 {iou_cost_name}")
            angles_decode_pred = angle_coder.decode(angles_encode_pred).reshape(-1, 1)
            gt_angles_decode = angle_coder.decode(gt_angles_encode).reshape(-1, 1)

            # 拼接 (x, y, w, h, a)
            bbox_pred_r = torch.cat([bbox_pred, angles_decode_pred], dim=1)  # (num_query, 5)
            gt_bboxes_r = torch.cat([normalize_gt_rbboxes, gt_angles_decode], dim=1)  # (num_gt, 5)

            if iou_cost_name == 'IoUCost':
                iou_cost = self.iou_cost(obb2xyxy(bbox_pred_r), obb2xyxy(gt_bboxes_r))
            else:
                iou_cost = self.iou_cost(bbox_pred_r, gt_bboxes_r)

        else:
            iou_cost = self.iou_cost(bbox_cxcywh_to_xyxy(bbox_pred), bbox_cxcywh_to_xyxy(normalize_gt_rbboxes)) #'IoUCost'

        if self.angle_cost is not None:
            angle_cost = self.angle_cost(angles_encode_pred, gt_angles_encode)
            cost = cls_cost + reg_cost + iou_cost + angle_cost
        else:
            cost = cls_cost + reg_cost + iou_cost

        # 3. do Hungarian matching on CPU using linear_sum_assignment
        cost = cost.detach().cpu()

        # if torch.isnan(cost).any() or torch.isinf(cost).any():
        #     print('Cost matrix contains NaN or Inf values, replacing them.')
        #     cost = torch.nan_to_num(cost, nan=float('inf'), posinf=float('inf'), neginf=float('inf'))

        if linear_sum_assignment is None:
            raise ImportError('Please run "pip install scipy" '
                              'to install scipy first.')
        cost_matrix = np.asarray(cost)

        # 如果仍然包含 NaN 或 Inf，则抛出错误或进行其他处理
        # contain_nan = np.isnan(cost_matrix).any() or np.isinf(cost_matrix).any()
        # if contain_nan:
        #     print('Cost matrix contains NaN or Inf after replacement!')
        #     # 这里可以选择抛出异常或返回一个默认值
        #     raise ValueError('Cost matrix contains invalid entries after replacement.')

        contain_nan = (True in np.isnan(cost_matrix))
        if contain_nan:
            a = 1
            print('Find!!!')

        matched_row_inds, matched_col_inds = linear_sum_assignment(cost_matrix)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(
            bbox_pred.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(
            bbox_pred.device)

        # 4. assign backgrounds and foregrounds
        # assign all indices to backgrounds first
        assigned_gt_inds[:] = 0
        # assign foregrounds based on matching results
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_labels[matched_col_inds]
        return AssignResult(
            num_gts, assigned_gt_inds, None, labels=assigned_labels)
