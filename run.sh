export nnUNet_raw="/mnt/data_1/dlr/data/nnunet/nnUNet_raw" ;
export nnUNet_preprocessed="/mnt/data_1/dlr/data/nnunet/nnUNet_preprocessed" ;
export nnUNet_results="/mnt/data_1/dlr/data/nnunet/nnUNet_results" ;

# conda init
conda activate sinseg

# 1. preprocess
# python train_cmu.py --preprocess --name normalloss --preprocess_dir /hot_data/dlr/datasets/cmu/
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --train --no_sbatch --desc all_ft0 --name normalloss & \
CUDA_VISIBLE_DEVICES=1 python train_cmu.py --train --no_sbatch --desc all_ft1 --name normalloss & \
CUDA_VISIBLE_DEVICES=2 python train_cmu.py --train --no_sbatch --desc all_ft2 --name normalloss & \
CUDA_VISIBLE_DEVICES=3 python train_cmu.py --train --no_sbatch --desc all_ft3 --name normalloss & \
CUDA_VISIBLE_DEVICES=4 python train_cmu.py --train --no_sbatch --desc all_ft4 --name normalloss 
# 2. pretrain
# CUDA_VISIBLE_DEVICES=2 python train_cmu.py --train --no_sbatch --desc all --name normalloss > ./out6.txt
# 3. test
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_pretrain --no_sbatch --desc ft0 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_pretrain --no_sbatch --desc ft1 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_pretrain --no_sbatch --desc ft2 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_pretrain --no_sbatch --desc ft3 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_pretrain --no_sbatch --desc ft4 --name normalloss

CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_sbatch --desc all_ft0 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_sbatch --desc all_ft1 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_sbatch --desc all_ft2 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_sbatch --desc all_ft3 --name normalloss ; \
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --test --no_sbatch --desc all_ft4 --name normalloss

# ensemble seg
CUDA_VISIBLE_DEVICES=3,4,5,6,7 /home/dlr/anaconda3/envs/ldm/bin/python seg.py \
    --is_pretrained \
    --image_dir /home/dlr/data/cache/lymph_node_data/private_52/image/ \
    --totalseg_dir /home/dlr/data/cache/lymph_node_data/private_52/segmentation \
    --save_dir /home/dlr/data/cache/lymph_node_data/private_52/ensembled_output_real_synt \
    --gpu 0 1 2 3 4 \
    --nfile_per_iter 1

CUDA_VISIBLE_DEVICES=3,4,5,6,7 /home/dlr/anaconda3/envs/ldm/bin/python seg.py \
    --is_pretrained \
    --image_dir /home/dlr/data/cache/lymph_node_data/public_86/image/ \
    --totalseg_dir /home/dlr/data/cache/lymph_node_data/public_86/segmentation \
    --save_dir /home/dlr/data/cache/lymph_node_data/public_86/ensembled_output_real_synt \
    --gpu 0 1 2 3 4 \
    --nfile_per_iter 1

CUDA_VISIBLE_DEVICES=3,4,5,6,7 /home/dlr/anaconda3/envs/ldm/bin/python seg.py \
    --image_dir /home/dlr/data/cache/lymph_node_data/private_52/image/ \
    --totalseg_dir /home/dlr/data/cache/lymph_node_data/private_52/segmentation \
    --save_dir /home/dlr/data/cache/lymph_node_data/private_52/ensembled_output_real \
    --gpu 0 1 2 3 4 \
    --nfile_per_iter 1

CUDA_VISIBLE_DEVICES=3,4,5,6,7 /home/dlr/anaconda3/envs/ldm/bin/python seg.py \
    --image_dir /home/dlr/data/cache/lymph_node_data/public_86/image/ \
    --totalseg_dir /home/dlr/data/cache/lymph_node_data/public_86/segmentation \
    --save_dir /home/dlr/data/cache/lymph_node_data/public_86/ensembled_output_real \
    --gpu 0 1 2 3 4 \
    --nfile_per_iter 1
