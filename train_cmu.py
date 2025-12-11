import os
import json
import math
import copy
import random
import shutil
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
from pathlib import Path
from itertools import chain
from medpy.metric import binary
from collections import defaultdict
from nnunetv2.run.run_training import run_training
from helpers.utils import LabelParser, OrganTypeBase
from skimage.morphology import binary_dilation, binary_erosion
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed, nnUNet_results
from nnunetv2.inference.predict_from_raw_data import predict_from_raw_data, get_output_folder
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprints, plan_experiments, preprocess as nnunet_preprocess



class Mapper:
    def __init__(self):
        self.mapping = {
            "100syn": 0,
            "200syn": 1,
            "300syn": 2,
            "400syn": 3,
            "500syn": 4,
            "600syn": 5,
            "all": 6,
            "real": 7,
            "ft0": 8,
            "ft1": 9,
            "ft2": 10,
            "ft3": 11,
            "ft4": 12,
        }
        
    def __len__(self):
        return len(self.mapping)
        
    def __getitem__(self, name):
        x = self.mapping.get(name.split('_')[0])
        # if 'ft' in name:
        #     return self.mapping['ft']
        return x
    
desc_fold_mapping = Mapper()  
name_id_mapping = {
    "normalloss": 105,
}


def multiclass_metrics_wrapper(fn, n, include_bg_metrics=False, hd95_infty=1000):
    def _impl(x, y, **kw):
        ret = {}
        for i in range(0 if include_bg_metrics else 1, n):
            fn_ = getattr(binary, fn)
            if (x == i).sum() == 0: ret[i] = np.nan if fn not in ('hd95', 'hd') else hd95_infty
            elif (y == i).sum() == 0: ret[i] = 0 if fn not in ('hd95', 'hd') else hd95_infty
            else: ret[i] = fn_(x == i, y == i, **kw)
        return ret
    return _impl


def maybe_mkdir(path, destroy_on_exist=False):
    if os.path.exists(path) and destroy_on_exist: shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return Path(path)


def create_link(src, dst, use_hard=False):
    if os.path.exists(dst):
       os.remove(dst)
    os.symlink(src, dst) if not use_hard else shutil.copyfile(src, dst)
    return dst 


def window_trunc(arr, a):
    a_min, a_max = a
    arr[arr < a_min] = a_min
    arr[arr > a_max] = a_max
    return arr


def make_train_test(name='normalloss',
                    dataset_id=105,
                    base="/mnt/data_1/dlr/data/datasets/msd_pancreas",):
    task_name = f"Dataset{dataset_id:03d}_{name}"
    task_ds_path = maybe_mkdir(os.path.join(nnUNet_raw, task_name))
    task_ds_tr_image_path = maybe_mkdir(os.path.join(nnUNet_raw, task_name, "imagesTr"), destroy_on_exist=True)
    task_ds_tr_label_path = maybe_mkdir(os.path.join(nnUNet_raw, task_name, "labelsTr"), destroy_on_exist=True)
    task_ds_ts_image_path = maybe_mkdir(os.path.join(nnUNet_raw, task_name, "imagesTs"), destroy_on_exist=True)
    task_ds_ts_label_path = maybe_mkdir(os.path.join(nnUNet_raw, task_name, "labelsTs"), destroy_on_exist=True)
    
    task_train_set_organized = zip(sorted(list((Path(base) / 'imagesTr').glob("*.nii.gz"))), sorted(list((Path(base) / 'labelsTr').glob("*.nii.gz"))))
    task_test_set_organized = zip(sorted(list((Path(base) / 'imagesTs').glob("*.nii.gz"))), sorted(list((Path(base) / 'labelsTs').glob("*.nii.gz"))))
        
    nnunet2real_mapping = defaultdict(dict)
    splits = [{"train": [], "val": []} for _ in range(len(desc_fold_mapping))]
    dataset = {"channel_names": {0: "CT"},
               'labels': {"background": 0,
                          "sup_mesenteric_1": 1,
                          "inf_mesenteric_1": 2,
                          "sup_mesenteric_2": 3,
                          "inf_mesenteric_2": 4,
                          "sup_mesenteric_3": 5,
                          "inf_mesenteric_3": 6,},
               'file_ending': ".nii.gz"}
    
    i = 0
    for image, label in tqdm(task_train_set_organized, total=len(list((Path(base) / 'imagesTr').glob("*.nii.gz"))), desc="syn set organize progress"):
        i += 1
        nnunet_id = f"{task_name}_{i:05d}"
        nnunet2real_mapping[nnunet_id]['image'] = str(image)
        nnunet2real_mapping[nnunet_id]['label'] = str(label)
        splits[desc_fold_mapping['all']]["train"].append(nnunet_id)
        create_link(image, task_ds_tr_image_path / f"{nnunet_id}_0000.nii.gz")
        create_link(label, task_ds_tr_label_path / f"{nnunet_id}.nii.gz")
        if i >= 700: break
    
    j = 0
    for image, label in tqdm(task_test_set_organized, total=len(list((Path(base) / 'imagesTs').glob("*.nii.gz"))), desc="real disease set organize progress"):
        i += 1
        j += 1
        nnunet_id = f"{task_name}_{i:05d}"
        nnunet2real_mapping[nnunet_id]['image'] = str(image)
        nnunet2real_mapping[nnunet_id]['label'] = str(label)
        [splits[_]["val"].append(nnunet_id) for _ in range(len(splits) - 5)]
        splits[desc_fold_mapping['real']]['train'].append(nnunet_id)
        create_link(image, task_ds_tr_image_path / f"{nnunet_id}_0000.nii.gz")
        create_link(image, task_ds_ts_image_path / f"{nnunet_id}_0000.nii.gz")
        create_link(label, task_ds_tr_label_path / f"{nnunet_id}.nii.gz")
        create_link(label, task_ds_ts_label_path / f"{nnunet_id}.nii.gz")

    dataset["numTraining"] = i
    for n in [100, 200, 300, 400, 500, 600]:
        splits[desc_fold_mapping[f"{n}syn"]]['train'] = splits[desc_fold_mapping['all']]['train'][:n]
    randomized_real = copy.deepcopy(splits[desc_fold_mapping['real']]['train'])
    random.shuffle(randomized_real)
    for cv in range(5):
        splits[desc_fold_mapping[f'ft{cv}']]['train'] = randomized_real[cv * 2: (cv + 1) * 2]
        
    with open(task_ds_path / "dataset.json", 'w') as f,\
        open(task_ds_path / "nnunet2real.json", 'w') as g:
        json.dump(dataset, f, indent=4)
        json.dump(dict(**nnunet2real_mapping), g, indent=4)
    
    maybe_mkdir(os.path.join(nnUNet_preprocessed, maybe_convert_to_dataset_name(dataset_id)))
    with open(os.path.join(nnUNet_preprocessed, maybe_convert_to_dataset_name(dataset_id), "splits_final.json"), 'w') as f:
        json.dump(splits, f, indent=4)
    
    return splits


def preprocess(dataset_id, name):
    print('Fingerprints extracting...')
    extract_fingerprints([dataset_id], check_dataset_integrity=True)
    print('Experiment planning...')
    plan_experiments([dataset_id], )
    nnunet_preprocess([dataset_id],  num_processes=[8], configurations=['3d_fullres'])
    
    with open(os.path.join(nnUNet_preprocessed, maybe_convert_to_dataset_name(dataset_id), "nnUNetPlans.json"), 'r') as f:
        raw = json.load(f)
    if name == 'normalloss': loss_name = 'ce_and_dice'
    elif name == 'proposedloss1': loss_name = 'weighted_ce_and_dice'
    elif name == 'proposedloss2': loss_name = 'delta_ce_and_dice'
    elif name == 'proposedlossall': loss_name = 'delta_weighted_ce_and_dice'
    raw['configurations']['3d_fullres']['loss_name'] = loss_name
    with open(os.path.join(nnUNet_preprocessed, maybe_convert_to_dataset_name(dataset_id), "nnUNetPlans.json"), 'w') as f:
        json.dump(raw, f, indent=4)
    
    
def train(dataset_id, resume=False, desc="", fold=0, epochs=1000, start_lr=1e-2, no_pretrain=False):
    if not ('ft' in desc or 'finetune' in desc):
        print("pretraining")
        run_training(str(dataset_id), configuration='3d_fullres', fold=fold, max_epoch=epochs, start_lr=start_lr, desc=desc, continue_training=resume)
    elif no_pretrain:
        print("finetuning from scratch")
        run_training(str(dataset_id), configuration='3d_fullres', fold=fold, max_epoch=epochs, start_lr=start_lr*0.1, desc=f'{desc}_scratch', continue_training=resume)
    else:
        print("finetuning")
        run_training(str(dataset_id), configuration='3d_fullres', fold=fold, max_epoch=epochs, start_lr=start_lr*0.1, desc=f'{desc}_finetune',
                     pretrained_weights=os.path.join(get_output_folder(dataset_id, desc=desc.split('_ft')[0], fold=desc_fold_mapping['ft' + desc[-1]]), "checkpoint_final.pth"))
    
    
def test(dataset_id, input_image_dir=None, input_label_dir=None, desc="", n_classes=7, only_metric_cal=False, fold=0, all_metrics=['dc', 'hd95']):
    task_name = maybe_convert_to_dataset_name(dataset_id)
    imagesTs = input_image_dir if input_image_dir is not None else os.path.join(nnUNet_raw, task_name, "imagesTs")
    labelsTs = input_label_dir if input_label_dir is not None else os.path.join(nnUNet_raw, task_name, "labelsTs")
    if not os.path.exists(labelsTs): labelsTs = None
    # predsTs = str(maybe_mkdir(os.path.join(nnUNet_raw, task_name, "predsTs")))
    # if not only_metric_cal:
    #     predict_from_raw_data(imagesTs, predsTs, 
    #                           get_output_folder(dataset_id, desc=desc), 
    #                           use_folds=(fold,), 
    #                           checkpoint_name="checkpoint_best.pth")
    if not only_metric_cal:
        predsTs =  os.path.join(get_output_folder(dataset_id, desc=desc, fold=fold), "validation")
        if not os.path.exists(predsTs) or not all([os.path.exists(os.path.join(predsTs, _)) for _ in os.listdir(imagesTs)]):
            predict_from_raw_data(imagesTs, predsTs, 
                                  get_output_folder(dataset_id, desc=desc), 
                                  use_folds=(fold,), 
                                  checkpoint_name="checkpoint_best.pth",verbose=True, num_processes_preprocessing=8)
    
    if labelsTs is not None:
        metrics = {}
        load = lambda x: sitk.GetArrayFromImage(sitk.ReadImage(x))
        for image in tqdm(Path(imagesTs).glob("*.nii.gz"), total=len(list(Path(imagesTs).glob("*.nii.gz")))):
            label = load(str(image).replace(imagesTs, labelsTs).replace("_0000.nii.gz", ".nii.gz"))
            pred = load(str(image).replace(imagesTs, predsTs).replace("_0000.nii.gz", ".nii.gz"))
            metrics[image.name] = {metric: multiclass_metrics_wrapper(metric, n_classes)(pred, label) for metric in all_metrics}
            
        classwise_metrics = {metric: {i: np.mean([x for _ in metrics.keys() if not np.isnan(x:=metrics[_][metric].get(i, np.nan))]) for i in range(0, 7)} for metric in all_metrics}
        
        with open(Path(predsTs) / f"metrics_{desc}.json", 'w') as f:
            json.dump({"instancewise": metrics, "classwise": classwise_metrics},
                       f, ensure_ascii=False, indent=4)
        
        print('\t'.join(map(str, classwise_metrics['dc'])))
    

def pipeline(args):
    name = args.name
    is_preprocess = args.preprocess
    is_train = args.train
    is_test = args.test
    desc = args.desc
    use_sbatch = not args.no_sbatch
    no_pretrain = args.no_pretrain
    
    if name.isnumeric(): name = [k for k in name_id_mapping.keys() if name_id_mapping[k] == int(name)][0]
    fold = desc_fold_mapping[desc]
    dataset_id = name_id_mapping[name]
    if is_preprocess:
        print("preprocessing")
        if not args.made_train_test: make_train_test(name=name, dataset_id=dataset_id, base=args.preprocess_dir)
        preprocess(dataset_id=dataset_id, name=name)
    if is_train:
        print("training")
        if not use_sbatch: train(dataset_id=dataset_id, desc=desc, fold=fold, no_pretrain=no_pretrain)
        else:
            print("sbatch "+\
                f"-D {os.path.dirname(__file__)} "+\
                f"-J nnunet_{name}_seg_{desc} "+\
                f"-o {os.path.join(maybe_mkdir(os.path.dirname(get_output_folder(dataset_id, desc=desc))), 'out.txt')} "+\
                f"-p smart_health_02 "+\
                "-N 1 "+\
                "-n 1 "+\
                "--cpus-per-task=4 "+\
                "--gpus=1 "+\
                f"--mem={96 if 'ft' not in desc else 128}G "+\
                f"--wrap \"python train_cmu.py --name {name} --train --desc {desc} --fold {fold} --no_sbatch\""
                )
    if is_test:
        print(f'testing, metric only={args.metric_only}')
        input_image_dir = os.path.join(nnUNet_raw, maybe_convert_to_dataset_name(dataset_id), "imagesTf") if 'ft' in desc or 'real' in desc else None
        input_label_dir = os.path.join(nnUNet_raw, maybe_convert_to_dataset_name(dataset_id), "labelsTf") if 'ft' in desc or 'real' in desc else None
        test(dataset_id=dataset_id, desc=desc, only_metric_cal=args.metric_only, fold=fold, input_image_dir=input_image_dir, input_label_dir=input_label_dir)
        
        
def standalone_test(dataset_id, 
                    input_image_dir,
                    output_label_dir,
                    input_label_dir=None, desc="", n_classes=7, only_metric_cal=False, all_metrics=['dc', 'hd95'], **kw):
    fold = desc_fold_mapping[desc]
    task_name = maybe_convert_to_dataset_name(dataset_id)
    if input_label_dir is None or not os.path.exists(input_label_dir): input_label_dir = None
    output_label_dir = str(maybe_mkdir(os.path.join(output_label_dir, desc)))
    
    if not only_metric_cal:
        predict_from_raw_data(input_image_dir, output_label_dir, 
                              get_output_folder(dataset_id, desc=desc), 
                              use_folds=(fold,), 
                              checkpoint_name="checkpoint_best.pth", **kw)
    
    if input_label_dir is not None:
        metrics = {}
        load = lambda x: sitk.GetArrayFromImage(sitk.ReadImage(x))
        for image in tqdm(Path(input_image_dir).glob("*.nii.gz"), total=len(list(Path(input_image_dir).glob("*.nii.gz")))):
            label = load(str(image).replace(input_image_dir, input_label_dir).replace("_0000.nii.gz", ".nii.gz"))
            pred = load(str(image).replace(input_image_dir, output_label_dir).replace("_0000.nii.gz", ".nii.gz"))
            metrics[image.name] = {metric: multiclass_metrics_wrapper(metric, n_classes)(pred, label) for metric in all_metrics}
            
        classwise_metrics = {metric: {i: np.mean([x for _ in metrics.keys() if not np.isnan(x:=metrics[_][metric].get(i, np.nan))]) for i in range(0, 7)} for metric in all_metrics}
        
        with open(Path(output_label_dir) / f"metrics_{desc}.json", 'w') as f:
            json.dump({"instancewise": metrics, "classwise": classwise_metrics},
                       f, ensure_ascii=False, indent=4)
        
        print('\t'.join(map(str, classwise_metrics['dc'])))
        

def standalone_boosting(input_label_dir, 
                        output_label_dir=None, input_totalseg_dir=None, fg_prob=0.0001, totalseg_version='v1'):
    npzs = sorted(list(Path(input_label_dir).rglob("*.npz")))
    labels = sorted(list(Path(input_label_dir).rglob("*.nii.gz")))
    totalsegs = sorted(list(Path(input_totalseg_dir).rglob("*.nii.gz"))) if input_totalseg_dir is not None else [None] * len(npzs)
    
    # boost
    parser = LabelParser(totalseg_version)
    if output_label_dir is None: output_label_dir = input_label_dir
    if not os.path.exists(output_label_dir): maybe_mkdir(output_label_dir)
    for label, npz, totalseg in tqdm(zip(labels, npzs, totalsegs), total=len(npzs), desc="boost progress"):
        probs = np.load(npz)['probabilities']
        boost = probs.copy()
        boost[0, boost[0] < 1 - fg_prob] = 0
        boost_label = boost.argmax(0).astype(np.uint8)
        
        if totalseg is not None:
            totalseg = sitk.GetArrayFromImage(sitk.ReadImage(totalseg))
            abd = parser.totalseg2mask(totalseg, [OrganTypeBase(name='colon', label=1), OrganTypeBase(name='small_bowel', label=1)])
            boost_label[~binary_dilation(abd)] = 0
        
        im = sitk.GetImageFromArray(boost_label)
        im.CopyInformation(sitk.ReadImage(label))
        sitk.WriteImage(im, os.path.join(output_label_dir, label.name))
    
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default="normalloss")
    parser.add_argument('--preprocess', action="store_true")
    parser.add_argument('--preprocess_dir', type=str, default="/mnt/data_1/dlr/data/datasets/msd_pancreas")
    parser.add_argument('--train', action="store_true")
    parser.add_argument('--test', action="store_true")
    parser.add_argument('--postprocess', action="store_true")
    
    parser.add_argument('--desc', type=str, default="200syn")
    parser.add_argument('--metric_only', action='store_true')
    parser.add_argument('--no_sbatch', action='store_true')
    parser.add_argument('--made_train_test', action='store_true')
    parser.add_argument('--no_pretrain', action='store_true')
    args, _ = parser.parse_known_args()
    
    if not args.postprocess:
        pipeline(args)
    else:
        standalone_boosting()
    # standalone_test(dataset_id=name_id_mapping["normalloss"],
    #                 input_image_dir="/ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/image",
    #                 output_label_dir="/ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/pred",
    #                 input_label_dir=None,
    #                 desc=args.desc,
    #                 save_probabilities=not args.desc == 'real')
    # if args.desc != 'real':
    #     standalone_boosting('/ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/pred/all_ft',
    #                         output_label_dir='/ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/pred/all_ft_boosted',
    #                         fg_prob=0.001)
    
    # python train_cmu.py --name normalloss --preprocess --train --desc all
    # sbatch -D /ailab/user/dailinrui-hdd/code/cmu -J yyr_seg_real -o /ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/logs/real.txt -p smart_health_02 -N 1 -n 1 --cpus-per-task=4 --gpus=1 --mem=96G --wrap "python train_cmu.py --desc real"
    # sbatch -D /ailab/user/dailinrui-hdd/code/cmu -J yyr_seg_all_ft -o /ailab/user/dailinrui-hdd/data/datasets/yyr_public_lymph/logs/all_ft.txt -p smart_health_02 -N 1 -n 1 --cpus-per-task=4 --gpus=1 --mem=128G --wrap "python train_cmu.py --desc all_ft"