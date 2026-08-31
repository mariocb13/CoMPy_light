# CoMPy: Computational Microstructure in Python Toolbox

> **Note on Public Release / Preview Version:**  
> This repository contains a **lightweight, core-functionality version** of CoMPy released to showcase implementation architecture, coding standards, and core processing pipelines. Novel fitting models, and experimental pipelines are temporarily withheld pending the publication of peer-reviewed manuscripts currently under review. The complete suite will be made publicly available upon publication at the [MaP Group GitHub](https://github.com/orgs/MaP-science/repositories)

---

CoMPy is an abbreviation for *Computational Microstructure in Python* (as well as a nod to *buddy* in Spanish, *compi*). It is a Python toolbox for the end-to-end analysis of quantitative and diffusion MRI data, designed to provide seamless workflows *from the (Bruker) scanner to final quantitative analysis*. It natively integrates with the [qMRI-BIDS standard](https://bids-specification.readthedocs.io/en/stable/appendices/qmri.html).

### Architecture & Modules

CoMPy is organized into three primary modules:

* **BIDS Organizer:** Built upon a modified version of [BrkRaw](https://github.com/BrkRaw/brkraw) to handle complex reconstructed data, multi-channel acquisitions, and [REMMI-sequence](https://remmi-toolbox.github.io/) protocols.
* **Preprocessing:** Pipeline tools for data reorganization, automated segmentation, spatial interpolation, and artifact removal (denoising, Gibbs ringing correction).
* **Quantitative Analysis:** Estimation tools for microstructural parameters, including Myelin Water Fraction (MWF), Bound Pool Fraction (BPF) from inversion-recovery magnetization transfer (MTIR), and Diffusion Tensor Imaging (DTI) metrics.

## Installation and dependencies

CoMPy has been tested with all its functionalities in Ubuntu 22.04, python 3.9 and 3.10, and MATLAB R2023a. It is recommended to use a virtual environment to avoid conflicts with other packages.

### Installation and suggested usage

```Shell
git clone https://github.com/CoM-BraiN/CoMPy.git
```

```Shell
conda create -n compy python=3.10
conda activate compy
```

```Shell
pip install numpy scipy nibabel pydicom dipy numba scikit-image joblib pandas progressbar2 joypy tabulate SimpleITK itk-elastix openpyxl nilearn
```

If **MATLAB** functions are required install the matlabengine package. Use the appropiate version for your MATLAB installation. For the case of Python 3.10 and MATLAB R2023a:

```Shell
pip install matlabengine==9.14.3
```

If **Segment Model Anything (SAM)** is required: 

```Shell
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install torch==2.0.1 torchvision==0.15.2
```

Additionally, you should get the SAM checkpoint files and put them in the `CoMPy/checkpoints/SAM` folder. You can download the [base](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth), the [large](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth) or the [huge](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) checkpoint files.


If **mrtrix3** is required, follow the instructions in the [official website](https://www.mrtrix.org/download/). For degibbs in 3D acquisitions, it is necessary to install the [Dev branch](https://github.com/MRtrix3/mrtrix3/tree/dev). For GNU/Linux systems, the main branch can be installed with the following commands:

```Shell
conda install -c mrtrix3 mrtrix3
```

If **FSL** is required follow the instructions in the [official website](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation).

### Dependencies

CoMPy relies on the implementation of other packages. Here I recap the most relevant ones. A few of them are in MATLAB, and [matlab.engine](https://pypi.org/project/matlabengine/) is required. Note that matlab.engine is pretty restrictive with the supported Python and Matlab versions. Hopefully, future versions will translate all the code to Python. The following packages are used by CoMPy:

#### Python packages
- [BrkRaw](https://github.com/BrkRaw/brkraw): BIDS organizer for Bruker data. I have modified it to handle complex recostructed data and REMMI-sequence acquisitions.
- [Dipy](https://dipy.org/): Brain extraction, MPPCA denoising & DTI Analysis.
- [Multicomponent T2](https://github.com/ejcanalesr/multicomponent-T2-toolbox): MWF analysis
- [SAM](): Segment Model Anything: AI-based tool for segmentation. It works reasonably well for brain extraction. Particuarly in preclinical data, where other tools are not available. It only supports 2D slices.
- [SimpleITK-Elastix](): Registration utilities

#### Matlab packages
- [tMPPCA](): Tensor MPPCA denoising
- [REMMI](https://github.com/remmi-toolbox/remmi-matlab): MWF and BPF analysis. Some limited recostruction tools for Bruker systems are also available.

#### Others
- [mrtrix3](https://www.mrtrix.org/): Degibbs ringing. For 3D acquisitions, it is necessary to install the Dev branch.
- [FSL](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki): Eddy current correction (Work in progress)

## Examples of use

### BIDS organizer

For test the BIDS organizer, you should download the [Demo dataset 1](https://drive.google.com/file/d/1ZeET1UBwM_8iIEufnY10QpxVqgvvBpAj/view?usp=drive_link) and unzip it.

Then, move the example `A1_bruker_to_bids.ipynb` to the parent folder  of `CoMPy` and run it. The notebook will create a BIDS dataset from the demo dataset.

Assuming that you are in the parent folder of `CoMPy`:

```Shell
mv CoMPy/examples/A1_bruker_to_bids.ipynb .
```

### Preprocessing

```Shell
mv CoMPy/examples/B1_preprocessing.ipynb .
```

### Analysis

#### Multicomponent T2

Demo dataset not ready for this case

```Shell
mv CoMPy/examples/C1_MESE_analysis.ipynb .
```

#### IRT1

```Shell
mv CoMPy/examples/C2_IRT1_analysis.ipynb .
```

#### DTI

```Shell
mv CoMPy/examples/C3_DTI_analysis.ipynb .
```


## TO DOES

### Coming soon

- FSL Eddy current correction
- Not enforce the use of the BIDS standard for Stack steps in the preprocessing module. The current roundabout would be to use a dummy json file.

### Future work

- Translate tMPPCA to Python
- Translate REMMI BPF to Python
- Translate REMMI MWF to Python

### Known bugs

- ZeroFillInterpolation slightly changes the "origin". Thus original and resampled images are not
exactly in the same position in the "world space".

## Credits

### Authors

[Mario Corral Bolaños](https://orbit.dtu.dk/en/persons/mario-corral-bola%C3%B1os) (mariocb@drcmr.dk) 

### Contributors

[Marco Pizzolato]() - A good part of the preprocessing code is inspired on Marco's original preprocessing workflow.