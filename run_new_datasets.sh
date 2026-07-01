#!/bin/bash
source ~/medsam_env/bin/activate
cd ~/Desktop/Medical-SAM-Adapter
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
echo "Starting new dataset experiments: $(date)"

echo "[1/8] Baseline — CVC: $(date)"
python3 train.py -dataset cvc \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name baseline_cvc -b 2 -vis 50

echo "[2/8] DCL Loss — CVC: $(date)"
python3 train.py -dataset cvc \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_loss_cvc -b 2 -vis 50 --dcl_mode loss

echo "[3/8] DCL Sampling — CVC: $(date)"
python3 train.py -dataset cvc \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_sampling_cvc -b 2 -vis 50 --dcl_mode sampling

echo "[4/8] DCL Full — CVC: $(date)"
python3 train.py -dataset cvc \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_full_cvc -b 2 -vis 50 --dcl_mode full

echo "[5/8] Baseline — BUSI: $(date)"
python3 train.py -dataset busi \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name baseline_busi -b 2 -vis 50

echo "[6/8] DCL Loss — BUSI: $(date)"
python3 train.py -dataset busi \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_loss_busi -b 2 -vis 50 --dcl_mode loss

echo "[7/8] DCL Sampling — BUSI: $(date)"
python3 train.py -dataset busi \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_sampling_busi -b 2 -vis 50 --dcl_mode sampling

echo "[8/8] DCL Full — BUSI: $(date)"
python3 train.py -dataset busi \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_full_busi -b 2 -vis 50 --dcl_mode full

echo "All done: $(date)"
