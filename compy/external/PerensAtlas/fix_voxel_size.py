import os
import SimpleITK as sitk
import numpy as np

def update_voxel_size(folder_path, new_voxel_size=[0.025, 0.025, 0.025]):
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.nii') or file_name.endswith('.nii.gz'):
            file_path = os.path.join(folder_path, file_name)
            print(f"Updating voxel size of {file_name} to {new_voxel_size}")
            image = sitk.ReadImage(file_path)

            image.SetSpacing(new_voxel_size)
            # sitk.WriteImage(image, file_path)

            # Set the origin to the center of the image
            # size = np.array(image.GetSize())
            # origin = np.array(image.GetOrigin())
            # spacing = np.array(image.GetSpacing())
            # new_origin = -size * spacing / 2
            image.SetOrigin([0, 0, 0])
            sitk.WriteImage(image, file_path)

            print(f"Voxel size of {file_name} updated to {new_voxel_size}")

            

if __name__ == "__main__":
    folder_path = "/home/mcbo/GitHub/qMRI/CoMPy/compy/external/PerensAtlas"
    update_voxel_size(folder_path)