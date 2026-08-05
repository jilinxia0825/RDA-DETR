# RDA-DETR

Official code release for **RDA-DETR**, a rotated object detection method built on the MMRotate/MMDetection framework.

This repository keeps the code needed to train and evaluate the RDA-DETR variants used in our experiments. The main configuration files are under `configs/rotated_rtdetr/`.

## Abstract

Oriented object detection (OOD) in aerial imagery is crucial for various applications, including resource monitoring, urban planning, and traffic management. In recent years, end-to-end object DEtectors with TRansformers (DETR) have garnered widespread attention due to their elimination of non-maximum suppression post-processing. Transformers are considered superior in learning orientation information, prompting numerous studies to integrate DETR-based methods into OOD tasks. However, this field continues to confront significant challenges. A primary issue is the unresolved tension between the need for a large number of object queries in dense scenes to enhance recall and the resulting rise in computational costs along with query redundancy in sparse scenes. Additionally, challenges such as feature misalignment and the entanglement between classification and localization features remain to be further investigated. Therefore, this paper proposes an efficient rotation-aware oriented object detector that integrates agent query interaction and task decoupling, termed RDA-DETR. Firstly, agent query and agent attention are introduced to expand the detectable object capacity with limited additional computational cost, thereby improving recall in dense scenes. Simultaneously, agent queries, serving as an "agent" for the original object queries, guide the model to focus on salient regions via agent attention, effectively alleviating the issue of redundant queries in sparse scenes. Secondly, a rotation-aware deformable attention is employed to acquire orientation-aligned feature sampling, enhancing sensitivity to object orientation. Lastly, a dual-branch task-decoupled design is introduced to separate localization and classification features, mitigating feature entanglement and further improving detection accuracy. In single-scale training and testing, the proposed RDA-DETR achieves competitive detection performance on the DOTA-v1.0, DOTA-v1.5, and FAIR1M-2.0 datasets. Compared with existing state-of-the-art methods, it achieves a favorable balance between accuracy and efficiency. This work improves robustness across dense and sparse aerial scenarios and delivers an efficient end-to-end framework for OOD.

## Framework

![RDA-DETR overall framework](resources/rda_detr_framework.png)

## Agent Attention

![Agent attention visualization](resources/agent_attention.png)

## Highlights

- Rotated RT-DETR style detector for oriented object detection.
- Angle prediction heads and rotated transformer heads for rotated bounding boxes.
- Configuration files for DOTA and FAIR1M style datasets.
- Training and testing scripts inherited from MMRotate.

## Installation

The recommended environment is PyTorch 1.11.0, MMCV 1.7.0, and MMDetection 2.28.2.

```bash
conda create -n rda-detr python=3.8 -y
conda activate rda-detr

# Install PyTorch with CUDA 11.3.
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch

# Install OpenMMLab dependencies.
pip install openmim
mim install mmcv-full==1.7.0
mim install mmdet==2.28.2

# Optional: install mmengine if it is required by your local toolchain.
pip install mmengine==0.10.1

# Install extra Python dependencies used by this project.
pip install scikit-learn

# Install RDA-DETR from this repository.
git clone https://github.com/jilinxia0825/RDA-DETR.git
cd /path/RDA-DETR
pip install -r requirements/build.txt
pip install -v -e .
```

The key dependencies include `torch`, `mmcv-full`, `mmdet`, `numpy`, `e2cnn`, `terminaltables`, and `scikit-learn`.

You do not need to clone MMRotate separately or copy files into another MMRotate directory; this repository already contains the modified `mmrotate` package.

## Data Preparation

Prepare the dataset in DOTA format. The default dataset roots are defined in:

- `configs/_base_/datasets/dotav1.py`
- `configs/_base_/datasets/dotav15.py`

Update `data_root` in those files to match your local dataset path. The expected split structure is:

```text
data_root/
  trainval/
    images/
    annfiles/
  test/
    images/
```

For DOTA image splitting utilities, see:

```text
tools/data/dota/
```

## Training

Single GPU:

```bash
python tools/train.py configs/rotated_rtdetr/rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dn_le90_epoch_60.py
```

Multi-GPU:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./tools/dist_train.sh configs/rotated_rtdetr/rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dn_le90_epoch_60.py 2
```

You can replace the config path with any file under `configs/rotated_rtdetr/`.

## Testing

```bash
bash tools/dist_test.sh \
  configs/rotated_rtdetr/rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dn_le90_epoch_60.py \
  work_dirs/new_refine/latest.pth \
  1 \
  --format-only \
  --eval-options submission_dir=work_dirs/submission
```

Use the checkpoint path generated by your own training run.

## Official Test Submission

### DOTA 1.0 and DOTA 1.5

For DOTA online evaluation, use `--format-only`. The dataset class will merge patch-level predictions back to the original image names, write `Task1_*.txt` files, and create a zip file under `submission_dir`.

DOTA 1.0 example:

```bash
CONFIG=configs/rotated_rtdetr/rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dn_le90_epoch_60.py
CHECKPOINT=work_dirs/rda_detr_dota10/latest.pth
SUBMISSION_DIR=work_dirs/dota10_test_submission

rm -rf ${SUBMISSION_DIR}
bash tools/dist_test.sh ${CONFIG} ${CHECKPOINT} 1 \
  --format-only \
  --eval-options submission_dir=${SUBMISSION_DIR}
```

Upload:

```text
work_dirs/dota10_test_submission/dota10_test_submission.zip
```

DOTA 1.5 example:

```bash
CONFIG=configs/rotated_rtdetr/rotated_rtdetr_pr50_dota15_psc_nq500_rotattn_dn_le90_epoch_60.py
CHECKPOINT=work_dirs/rda_detr_dota15/latest.pth
SUBMISSION_DIR=work_dirs/dota15_test_submission

rm -rf ${SUBMISSION_DIR}
bash tools/dist_test.sh ${CONFIG} ${CHECKPOINT} 1 \
  --format-only \
  --eval-options submission_dir=${SUBMISSION_DIR}
```

Upload:

```text
work_dirs/dota15_test_submission/dota15_test_submission.zip
```

Official DOTA evaluation page: [https://captain-whu.github.io/DOTA/evaluation.html](https://captain-whu.github.io/DOTA/evaluation.html). Choose the corresponding DOTA-v1.0 or DOTA-v1.5 Task1 evaluation server on that page.

### FAIR1M 2.0

For FAIR1M 2.0, we use a DOTA-format training and testing pipeline. First crop the original FAIR1M images and convert the FAIR1M XML annotations to DOTA-style annotations with `fair_to_dota.py`. Then train and test it in the same way as DOTA. After testing, convert the generated DOTA-format `Task1_*.txt` results to the FAIR1M 2.0 official submission format with `dota_to_fair.py`.

Convert FAIR1M annotations to DOTA format:

```bash
python tools/data/fair1m/fair_to_dota.py \
  /path/to/FAIR1M2.0/train \
  /path/to/FAIR1M2.0_DOTA/train

python tools/data/fair1m/fair_to_dota.py \
  /path/to/FAIR1M2.0/validation \
  /path/to/FAIR1M2.0_DOTA/val
```

Crop/split the converted data with the configs under `tools/data/fair1m/split/split_configs/`. The split tool writes the final DOTA-style patch dataset as `images/` and `annfiles/`.

```bash
cd tools/data/fair1m/split
python img_split.py --base-json split_configs/ss_trainval.json
python img_split.py --base-json split_configs/ss_test.json
```

Then update `data_root` in `configs/_base_/datasets/fair1m2_0.py` to the generated split dataset root and train/test using the same workflow as DOTA.

Convert DOTA-format test results to FAIR1M 2.0 XML submission format:

```bash
python tools/data/fair1m/dota_to_fair.py \
  work_dirs/fair1m20_dota_submission \
  work_dirs/fair1m20_xml_submission \
  /path/to/FAIR1M2.0_DOTA/split_ss_fair1m20/test/images

cd work_dirs/fair1m20_xml_submission
zip -r ../fair1m20_xml_submission.zip ./*.xml
```

Official FAIR1M benchmark page: [https://www.gaofen-challenge.com/benchmark](https://www.gaofen-challenge.com/benchmark).

## Main Configs

Representative configs:

- `rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dn_le90_epoch_60.py`
- `rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_dhead_le90_epoch_60.py`
- `rotated_rtdetr_pr50_dota_psc_nq500_agent50_rotattn_ms_le90_epoch_60.py`
- `rotated_rtdetr_pr50_dota15_psc_nq500_rotattn_dn_le90_epoch_60.py`
- `rotated_rtdetr_pr50_fair1m20_psc_nq500_rotattn_le90_epoch_60.py`

## Notes

- Model checkpoints, logs, `work_dirs/`, IDE files, and temporary outputs are intentionally excluded from this release.
- Trained models will be released soon.
- Please check and update dataset paths before training.
- This codebase is research code and follows the original MMRotate training workflow.

## Citation

If this repository is useful for your research, please cite our paper. The BibTeX entry will be added after the final publication information is available.

```bibtex
@article{rda_detr,
  title={RDA-DETR},
  author={},
  journal={},
  year={}
}
```

## Acknowledgement

This project is based on MMRotate, MMDetection, MMCV, and RT-DETR related open-source implementations. We thank the authors and contributors of these projects.
