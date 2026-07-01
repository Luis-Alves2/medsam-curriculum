# Dynamic Curriculum Learning for Medical Image Segmentation

**Trabalho de conclusão de curso — CIn, UFPE**  
Luís Eduardo Alves — lema@cin.ufpe.br

Este repositório estende o [Medical SAM Adapter (Med-SA)](https://github.com/ImprintLab/Medical-SAM-Adapter) com um mecanismo original de **Dynamic Curriculum Learning (DCL)**.

---

## Visão Geral

O Med-SA adapta o [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) para segmentação de imagens médicas via módulos Adapter. Este trabalho **não modifica a arquitetura** — a contribuição está em como os dados são apresentados ao modelo durante o fine-tuning.

O mecanismo DCL:
1. Calcula um **score de dificuldade por amostra** combinando Dice Loss individual e variância temporal das predições
2. Usa **WeightedRandomSampler** para priorizar amostras difíceis (DCL Sampling)
3. Aplica **escalonamento dinâmico da loss** proporcional ao score de dificuldade (DCL Loss)
4. Avalia o impacto isolado e combinado de cada componente via estudo de ablação

### Fórmula do Score de Dificuldade

```
s_i = L~_i + λ · V~_i
```

Onde `L~_i` é o Dice Loss normalizado e `V~_i` é a variância temporal normalizada das predições nas últimas 3 épocas.

---

## Datasets

| Dataset | Modalidade | Imagens | Split (treino/val/teste) |
|---|---|---|---|
| ISIC 2018 Task 1 | Dermoscopia | 2.594 | 2075 / 260 / 259 |
| Kvasir-SEG | Endoscopia GI | 1.000 | 800 / 100 / 100 |
| CVC-ClinicDB | Colonoscopia | 612 | 489 / 61 / 62 |
| BUSI | Ultrassom mamário | 647 | 517 / 65 / 65 |

Todos os splits usam proporção 80/10/10 com semente fixa (seed=24).

---

## Arquivos Principais

| Arquivo | Descrição |
|---|---|
| `curriculum.py` | Implementação do DCL: scoring, sampling, loss scaling — contribuição principal |
| `train.py` | Loop de treinamento estendido com suporte a DCL |
| `function.py` | Função de treino por época com coleta de métricas por amostra |
| `evaluate_average.py` | Avaliação com múltiplas execuções e métricas por quartil |
| `dataset/isic2018.py` | Loader ISIC 2018 Task 1 |
| `dataset/kvasir.py` | Loader Kvasir-SEG |
| `dataset/cvc_clinicdb.py` | Loader CVC-ClinicDB (novo) |
| `dataset/busi.py` | Loader BUSI (novo) |
| `results/` | CSVs com resultados do estudo de ablação completo |
| `figures/` | Figuras qualitativas e curvas de aprendizado |

---

## Ambiente

```bash
# Hardware utilizado
GPU: AMD RX 9060 XT (16GB VRAM)
ROCm: 7.2
PyTorch: 2.11.0+rocm7.2
Python: 3.12
```

```bash
# Criar ambiente virtual
python3 -m venv ~/medsam_env
source ~/medsam_env/bin/activate
pip install -r requirements.txt
```

Variáveis de ambiente necessárias para ROCm (adicionar ao `~/.bashrc`):
```bash
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8
export HSA_OVERRIDE_GFX_VERSION=12.0.1
```

---

## Uso

### Baseline (sem DCL)
```bash
python3 train.py -dataset kvasir \
  -data_path ./data \
  -sam_ckpt ./checkpoints/sam_vit_b_01ec64.pth \
  -exp_name baseline_kvasir -b 2 -vis 50
```

### DCL Loss
```bash
python3 train.py -dataset kvasir \
  -data_path ./data \
  -sam_ckpt ./checkpoints/sam_vit_b_01ec64.pth \
  -exp_name dcl_loss_kvasir -b 2 --dcl_mode loss
```

### DCL Sampling
```bash
python3 train.py ... --dcl_mode sampling
```

### DCL Full (Loss + Sampling)
```bash
python3 train.py ... --dcl_mode full
```

### Parâmetros DCL disponíveis
| Parâmetro | Default | Descrição |
|---|---|---|
| `--dcl_mode` | `none` | `none`, `loss`, `sampling`, `full` |
| `--warmup_epochs` | `10` | Épocas de warm-up com amostragem uniforme |
| `--score_update_freq` | `5` | Frequência de reranking (em épocas) |
| `--lambda_var` | `0.5` | Peso da variância temporal no score |
| `--pred_window` | `3` | Janela de épocas para variância temporal |
| `--ema_alpha` | `1.0` | Fator EMA para suavização de scores (1.0 = desativado) |

### Avaliação
```bash
python3 evaluate_average.py
```
Resultados salvos em `results/ablation_results_averaged.csv`.

---

## Créditos

Este repositório é derivado do [Medical SAM Adapter](https://github.com/ImprintLab/Medical-SAM-Adapter) de Wu et al. (2023). A arquitetura base, os módulos Adapter, e o pipeline de treinamento original pertencem aos autores originais. As contribuições deste trabalho estão restritas ao mecanismo DCL (`curriculum.py`), aos loaders de novos datasets (`dataset/busi.py`, `dataset/cvc_clinicdb.py`), e às modificações no pipeline de treinamento e avaliação.

```bibtex
@article{wu2025medical,
  title={Medical SAM Adapter: Adapting Segment Anything Model for Medical Image Segmentation},
  author={Wu, Junde and Ji, Wei and Fu, Huazhu and Xu, Min and Xu, Yanwu and Jin, Yueming},
  journal={Medical Image Analysis},
  volume={102},
  pages={103547},
  year={2025}
}
```
