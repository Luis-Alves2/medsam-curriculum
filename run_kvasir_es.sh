#!/bin/bash
source ~/medsam_env/bin/activate
cd ~/Desktop/Medical-SAM-Adapter
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
echo "Starting Kvasir DCL experiments with early stopping: $(date)"

echo "[1/3] DCL Loss — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_loss_kvasir_es -b 2 -vis 50 --dcl_mode loss \
  --early_stopping_patience 20

echo "[2/3] DCL Sampling — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_sampling_kvasir_es -b 2 -vis 50 --dcl_mode sampling \
  --early_stopping_patience 20

echo "[3/3] DCL Full — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_full_kvasir_es -b 2 -vis 50 --dcl_mode full \
  --early_stopping_patience 20

echo "All done: $(date)"
