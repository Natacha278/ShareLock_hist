# Slide training setup

## Initialize
Salloc setup
```Bash
cd /project/rrg-josedolz/natgill/ShareLock_hist/slide_training
salloc --gpus=h100:1 --cpus-per-task=16 --mem=80G --time=02:00:00 --account=rrg-josedolz
```

Env
```Bash
export HDF5_USE_FILE_LOCKING=FALSE
module load StdEnv/2023 python/3.11
source /home/natgill/envs/biomed/bin/activate
```

Variables
```Bash
BAGS=$SCRATCH/tcga_bags_fp16
FEATS=$SCRATCH/tcga_trident/20x_256px_0px_overlap/features_uni_v2
TXT=/project/rrg-josedolz/natgill/data/tcga_report_dataset/tcga_reports/tcga_reports_BioLORD-2023.pt
RUNS=/project/rrg-josedolz/natgill/ShareLock_hist/runs_slide_data
ARCH=/project/rrg-josedolz/natgill/data/patch_datasets/uni_2h_feat/arch/arch_pubmed.pt
TEST_FEATS=/project/rrg-josedolz/natgill/data/patch_datasets/uni_2h_feat
TXT_MODEL=/project/rrg-josedolz/natgill/weights/BioLORD-2023
ROOT=/project/rrg-josedolz/natgill
```

Pre trained MLP Quilt checkpoints
```Bash
SMALL_MLP=/project/rrg-josedolz/natgill/ShareLock_hist/runs/biolord_text_small/model_best.pt
BIG_MLP=/project/rrg-josedolz/natgill/ShareLock_hist/runs/biolord_text_large/model_best.pt
```

## Pre Load

Preload copy Quilt pairs:
```Bash
cp $ROOT/data/quilt1m/quilt_pairs_t05_biolord.pt $SLURM_TMPDIR/ 
```

Pre load data TCGA BAGS
```Bash
python stage_bags.py --src $SCRATCH/tcga_bags_fp16 --dst $SLURM_TMPDIR/bags --txt-feats $TXT --workers 16
```


## CONCH-Z / LIMIT training

Basic training
```Bash
python train_limit.py \
    --features-dir $SLURM_TMPDIR/bags --txt-feats $TXT \
    --txt-model $TXT_MODEL \
    --init-txt-from $BIG_MLP \
    --attn-target-eff 500 \
    --test-feats $TEST_FEATS --arch-feats $ARCH \
    --num-workers 10 --runs-dir $RUNS --run-name limit_z
```

Tests: 
```Bash
python train_limit.py \
    --features-dir $SLURM_TMPDIR/bags --txt-feats $TXT \
    --init-txt-from /project/rrg-josedolz/natgill/ShareLock_hist/runs/biolord_text_d4_w4096_e10_20261102-120022/model_best.pt \
    --lr 0 \
    --test-feats $TEST_FEATS --txt-model $TXT_MODEL --arch-feats $ARCH \
    --num-workers 8 --runs-dir $RUNS --run-name limit_z_test
```

```Bash
python train_limit.py \
    --features-dir $SLURM_TMPDIR/bags --txt-feats $TXT \
    --init-txt-from /project/rrg-josedolz/natgill/ShareLock_hist/runs/biolord_text_d4_w4096_e10_20261102-120022/model_best.pt \
    --no-weighting \
    --test-feats $TEST_FEATS --txt-model $TXT_MODEL --arch-feats $ARCH \
    --num-workers 8 --runs-dir $RUNS --run-name limit_z_test
```

```Bash
python eval_projection.py --ckpt /project/rrg-josedolz/natgill/ShareLock_hist/runs_slide_data/limit_z_attn100_1111-1031/model_last_projection.pt \
    --hub-correction csls \
    --test-feats $TEST_FEATS --txt-model $TXT_MODEL 
```


Train mix Quilt + TCGA
```Bash
python train_limit_mix.py \
    --features-dir $SLURM_TMPDIR/bags --txt-feats $TXT \
    --init-txt-from $BIG_MLP\
    --test-feats $TEST_FEATS --txt-model $TXT_MODEL --arch-feats $ARCH \
    --num-workers 8 --runs-dir $RUNS --run-name limit_z_quilt \
     --attn-target-eff 500 \
    --quilt-weight 1.0 \
    --pairs $SLURM_TMPDIR/quilt_pairs_t05_biolord.pt

```
