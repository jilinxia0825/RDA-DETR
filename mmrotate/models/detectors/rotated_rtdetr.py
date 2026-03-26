"""by lyuwenyu
"""

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import random 
import numpy as np 

from mmrotate.models.builder import ROTATED_DETECTORS
from .single_stage import RotatedSingleStageDetector

@ROTATED_DETECTORS.register_module()
class RotatedRTDETR(RotatedSingleStageDetector):

    def __init__(self,
                 backbone,
                 neck,
                 bbox_head,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(RotatedRTDETR, self).__init__(backbone, neck, bbox_head, train_cfg,
                                   test_cfg, pretrained, init_cfg)

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None):

        super(RotatedSingleStageDetector, self).forward_train(img, img_metas)
        x = self.extract_feat(img)

        # 检查是否包含 NaN，并对 x 进行处理
        # for i, feature in enumerate(x):
        #     if torch.isnan(feature).any():
        #         print(f'Feature map {i} contains NaN, replacing NaN with 0.')
        #         # 使用 torch.nan_to_num 替换 NaN 为 0
        #         x[i] = torch.nan_to_num(feature, nan=0.0, posinf=1e6, neginf=-1e6)

        cost_matrix = np.asarray(x[0].cpu().detach())
        contain_nan = (True in np.isnan(cost_matrix))
        if contain_nan:
            a = 1
            print('Find!!!')
            for i in range(len(img_metas)):
                print('The image is', img_metas[i]['filename'])
        losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
                                              gt_labels, gt_bboxes_ignore)
        return losses

    def rbox2result(self, bboxes, labels, num_classes):
        """Convert detection results to a list of numpy arrays.

        Args:
            bboxes (torch.Tensor | np.ndarray): shape (n, 5)
            labels (torch.Tensor | np.ndarray): shape (n, )
            num_classes (int): class number, including background class

        Returns:
            list(ndarray): bbox results of each class
        """
        if bboxes.shape[0] == 0:
            return [np.zeros((0, 9), dtype=np.float32) for i in range(num_classes)]  # TODOinsert
        else:
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.detach().cpu().numpy()  # dets,rboxes[keep],scores_k[keep]
                labels = labels.detach().cpu().numpy()

            return [bboxes[labels == i, :] for i in range(num_classes)]
        
    def simple_test(self, img, img_metas, rescale=False):
        cfg = self.test_cfg

        feat = self.extract_feat(img)
        results_list = self.bbox_head.simple_test_bboxes(feat, img_metas, rescale=rescale)
        # bbox_list = self.bbox_head.get_bboxes(
        #     *outs, img_metas, rescale=rescale)
        # skip post-processing when exporting to ONNX
        bbox_results = [
            self.rbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list]
        return bbox_results
