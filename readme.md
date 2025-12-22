# 0. choose nnunet id
change the nnunet id at line 53 in `train_cmu.py`<br>

# 1. preprocess dataset
`python train_cmu.py --preprocess --name normalloss --preprocess_dir <path_to_the_dataset_I_sent_you>`

# 2. train baselines
```
# fold 1
CUDA_VISIBLE_DEVICES=0 python train_cmu.py --train --no_pretrain --no_sbatch --desc ft0 --name normalloss
# fold 2
python train_cmu.py --train --no_pretrain --no_sbatch --desc ft1 --name normalloss
# fold 3
python train_cmu.py --train --no_pretrain --no_sbatch --desc ft2 --name normalloss
# fold 4
python train_cmu.py --train --no_pretrain --no_sbatch --desc ft3 --name normalloss
# fold 5
python train_cmu.py --train --no_pretrain --no_sbatch --desc ft4 --name normalloss
```

# 3. pretrain model
use all pretrain cases <br>
`python train_cmu.py --train --no_sbatch --desc all --name normalloss`<br>
use 300 pretrain cases <br>
`python train_cmu.py --train --no_sbatch --desc 300syn --name normalloss`

# 4. finetune model
```
# use all pretrain cases
# fold 1
python train_cmu.py --train --no_sbatch --desc all_ft0 --name normalloss
# fold 2
python train_cmu.py --train --no_sbatch --desc all_ft1 --name normalloss
# fold 3
python train_cmu.py --train --no_sbatch --desc all_ft2 --name normalloss
# fold 4
python train_cmu.py --train --no_sbatch --desc all_ft3 --name normalloss
# fold 5
python train_cmu.py --train --no_sbatch --desc all_ft4 --name normalloss

# use 300 pretrain cases
# fold 1
python train_cmu.py --train --no_sbatch --desc 300syn_ft1 --name normalloss
...
```

# 5. inference & postprocessing
pretrained<br>
`python train_cmu.py --test --desc all`<br>
add `--postprocess` and `--fg_prob 0.001` flags if use postprocess<br>
baseline (fold 1)<br>
`python train_cmu.py --test --desc ft1 --no_pretrain`<br>
finetune (fold 1)<br>
`python train_cmu.py --test --desc all_ft1`<br>