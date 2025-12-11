# 0. choose nnunet id
change the nnunet id at line 53 in `train_cmu.py`

# 1. preprocess dataset
`python train_cmu.py --preprocess --name normalloss --preprocess_dir <path_to_the_dataset_I_sent_you>`

# 2. train baselines
```
# fold 1
python train_cmu.py --train --no_pretrain --no_sbatch --desc ft0 --name normalloss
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

# 5. inference & boosting
pretrained<br>
`python seg.py --save_dir <dir_to_save_intermediate_and_final_results> --image_dir <dir_to_raw_input_CTs> --totalseg_dir <dir_to_totalsegs_with_same_name_as_CTs> --is_pretrained`<br>
baseline<br>
`python seg.py --save_dir <dir_to_save_intermediate_and_final_results> --image_dir <dir_to_raw_input_CTs> --totalseg_dir <dir_to_totalsegs_with_same_name_as_CTs>`<br>
the results are saved to `<dir_to_save_intermediate_and_final_results>/preds_buffer/fold_<n>` (fold-wise prediction), `<dir_to_save_intermediate_and_final_results>/ensemble_buffer` (ensembled prediction), `<dir_to_save_intermediate_and_final_results>/finals` (postprocessed prediction)