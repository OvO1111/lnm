from SimpleITK import ReadImage, GetArrayFromImage, GetImageFromArray, WriteImage
import numpy as np
from pathlib import Path


def verify_dataset(path):
    data = GetArrayFromImage(ReadImage(path))
    print('path:', path, end=' ')
    print(f"Data shape: {data.shape}", end=' ')
    print(f"Contains NaNs: {np.isnan(data).any()}", end=' ')
    print(f"min: {data.min()}, max: {data.max()}, diff: {data.max() - data.min()}", end=' ')
    
    
for path in Path('/hot_data/dlr/datasets/cmu').rglob('*.nii.gz'):
    verify_dataset(path)
    print("\n")


def change_data1(path):
    im = ReadImage(path)
    data = GetArrayFromImage(im)
    data[data < -1000] = -1000
    data[data > 1600] = 1600
    im2 = GetImageFromArray(data)
    im2.CopyInformation(im)
    WriteImage(im2, path)
    


# p = '/hot_data/dlr/datasets/cmu/imagesTr/Dataset105_normalloss_00472_0000.nii.gz'
# verify_dataset(p)

# change_data1('/hot_data/dlr/datasets/cmu/imagesTr/Dataset105_normalloss_00261_0000.nii.gz')
# change_data1('/hot_data/dlr/datasets/cmu/imagesTr/Dataset105_normalloss_00472_0000.nii.gz')