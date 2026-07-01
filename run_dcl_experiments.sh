#!/bin/bash
# run_dcl_experiments.sh
# Runs all 6 DCL configurations sequentially (3 modes x 2 datasets)
# Estimated total time: ~40 hours

source ~/medsam_env/bin/activate
cd ~/Desktop/Medical-SAM-Adapter

# Disable suspend (resets on reboot, so run this before launching)
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target

echo "Starting DCL experiments: $(date)"

# --- ISIC 2018 ---
#echo "[1/6] DCL Loss — ISIC 2018: $(date)"
#python3 train.py -dataset isic2018 \
#  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
#  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
#  -exp_name dcl_loss_isic2018_vBash -b 2 -vis 1 --dcl_mode loss

#echo "[2/6] DCL Sampling — ISIC 2018: $(date)"
#python3 train.py -dataset isic2018 \
#  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
#  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
#  -exp_name dcl_sampling_isic2018_vBash -b 2 -vis 1 --dcl_mode sampling

#echo "[3/6] DCL Full — ISIC 2018: $(date)"
#python3 train.py -dataset isic2018 \
#  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
#  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
#  -exp_name dcl_full_isic2018_vBash -b 2 -vis 1 --dcl_mode full

# --- Kvasir-SEG ---
echo "[4/6] DCL Loss — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_loss_kvasir_vBash -b 2 -vis 50 --dcl_mode loss

echo "[5/6] DCL Sampling — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_sampling_kvasir_vBash -b 2 -vis 50 --dcl_mode sampling

echo "[6/6] DCL Full — Kvasir: $(date)"
python3 train.py -dataset kvasir \
  -data_path /home/luisalves/Desktop/Medical-SAM-Adapter/data \
  -sam_ckpt /home/luisalves/Desktop/Medical-SAM-Adapter/checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_full_kvasir_vBash -b 2 -vis 50 --dcl_mode full

echo "All experiments complete: $(date)"
