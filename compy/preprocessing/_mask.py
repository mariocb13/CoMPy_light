import os
import numpy as np
import copy

import nibabel as nib
import matplotlib.pyplot as plt
from dipy.segment.mask import median_otsu

from ..utils import DEFAULT
from ._preprocessing import Mask

class MaskRATS(Mask):
    """ Class wrapper for RATS (Rapid Automatic Tissue Segmentation) mask 
    
    Works properly for whole brain 3D volumes. You will probably need to tune the
    intensity threshold and expected volume parameters.

    Parameters
    ----------
    vol_idx : int, optional
        Volume index to be used if input is 4D. Default: None
    threshold : int, optional
        Intensity hreshold for the mask. Default: 650
    expected_volume : int, optional
        Expected volume for the mask. Default: 1500
    bids_label : str, optional
        BIDS label for the output file. Default: None. E.g., label = 'brain' will result in 'sub-01_label-brain_mask.nii.gz'
    bids_desc : str, optional
        BIDS description for the output file. Default: None. E.g., desc = 'SEreadout' will result in 'sub-01_desc-SEreadout_mask.nii.gz'
    
    References
    ----------

    [1] https://iibi.uiowa.edu/rats-overview
    [2] Oguz I, Zhang H, Rumple A, Sonka M. RATS: Rapid Automatic Tissue Segmentation in rodent brain MRI.
        Journal of neuroscience methods (2014) vol. 221 pp. 175 - 182.

    """

    def __init__(self, vol_idx = None, threshold = 650, expected_volume = 1500, bids_label = None, bids_desc = None):
        self.vol_idx = vol_idx
        self.threshold = threshold
        self.expected_volume = expected_volume
        self.bids_label = bids_label
        self.bids_desc = bids_desc

    def get_parameters(self):
        params = copy.deepcopy(self.__dict__)
        return params
    
    def apply(self, in_path, output_dir):
        '''
        Run the method

        Parameters
        ----------
        in_path : str
            Input file - Needs to be a 3D or 4D nifti file.
            4D requires fourth_d_index to be specified.
        output_dir : str
            Output directory
        mask_name : str
            Optional. File name for the mask. Default: mask.nii.gz

        Returns
        -------
        output_file : str
            File path to the output file
        '''
        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        input_proxy = nib.load(in_path)
        
        if len(input_proxy.shape) < 3:
            raise ValueError('Input file needs to be a 3D Nifti file')
        if len(input_proxy.shape) == 4:
            if not self.vol_idx:
                raise ValueError('Input file is 4D. Please specify the volume index to be used with five_d_index')
            else:
                input_volume = np.asanyarray(input_proxy.dataobj)[..., self.vol_idx]
        else:
            input_volume = np.asanyarray(input_proxy.dataobj)

        # save the input_volume
        tmp_vol_path = os.path.join(output_dir, 'tmp_vol.nii.gz')
        nib.save(nib.Nifti1Image(input_volume, affine = input_proxy.affine, header = input_proxy.header), tmp_vol_path)
        output_path =  self.get_output_name(in_path, output_dir, self.bids_label, self.bids_desc)
        rats_command = os.path.join(DEFAULT.rats_executable, "RATS_MM")
        command = f"{rats_command} {tmp_vol_path} {output_path} -t {self.threshold} -v {self.expected_volume}"
        os.system(command)
        
        # remove the tmp_vol
        os.remove(tmp_vol_path)

        return output_path
    pass

class MaskSAM2D(Mask):
    """ Class wrapper for Segment Anything Model (SAM) mask 
    
    References
    ----------
    [1] https://github.com/facebookresearch/segment-anything

    """
    def __init__(self, input_point, input_label, model_type = None, sam_checkpoint = None,
                 complex2magnitude = False, bids_label = None, bids_desc = None, filter_func = None) -> None:
        """
        Parameters
        ----------
        input_point : numpy array
            List of coordinates for the input points for the segmentation. E.g. np.array([[x1, y1], [x2, y2]])
        input_label : numpy array
            Label for the point to be used as seed. E.g. np.array([0, 1])
        model_type : str, optional
            Model type to be used. Options: vit_b, vit_l, vit_h. Default: vit_l
        sam_checkpoint : str, optional
            Path to the SAM checkpoint. If not specified, the default checkpoint will be used. Default: None
        complex2magnitude : bool, optional
            If True, convert the input image to magnitude. Default: True
        bids_label : str, optional
            BIDS label for the output file. Default: None. E.g., label = 'brain' will result in 'sub-01_label-brain_mask.nii.gz'
        bids_desc : str, optional
            BIDS description for the output file. Default: None. E.g., desc = 'SEreadout' will result in 'sub-01_desc-SEreadout_mask.nii.gz'
        filter_func : function, optional
            Function to be applied to the input image before segmentation. Default: None.
            E.g., filter_func = lambda x: exposure.adjust_gamma(x, gamma=0.5, gain=1)
        """
        self.input_point = input_point
        self.input_label = input_label
        self.init_model(model_type, sam_checkpoint)
        self.complex2magnitude = complex2magnitude
        self.bids_label = bids_label
        self.bids_desc = bids_desc
        self.filter_func = filter_func

    def init_model(self, model_type, sam_checkpoint):
        if sam_checkpoint is None:
            if model_type is None:
                model_type = "vit_l"
            if model_type == "vit_b":
                sam_checkpoint = DEFAULT.sam_checkpoint_vit_b
            elif model_type == "vit_l":
                sam_checkpoint = DEFAULT.sam_checkpoint_vit_l
            elif model_type == "vit_h":
                sam_checkpoint = DEFAULT.sam_checkpoint_vit_h
        else:
            if model_type is None:
                raise ValueError("Please specify the model type (vit_b, vit_l or vit_h) when using a custom SAM checkpoint")
            print("Using SAM checkpoint: {}".format(sam_checkpoint))

        self.sam_checkpoint = sam_checkpoint
        self.model_type = model_type

    def get_parameters(self):
        params = copy.deepcopy(self.__dict__)
        return params

    def _get_2d_slice(self, volume):
        # Create a tuple of slice(None) for the first two dimensions and 0 for the rest
        slicer = (slice(None), slice(None)) + (0,) * (volume.ndim - 2)
        return volume[slicer]

    def _show_mask(self, mask, ax, random_color=False):
        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
        else:
            color = np.array([30/255, 144/255, 255/255, 0.6])
        h, w = mask.shape[-2:]
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
        ax.imshow(mask_image)
        
    def _show_points(self, coords, labels, ax, marker_size=375):
        pos_points = coords[labels==1]
        neg_points = coords[labels==0]
        ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
        ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   

    def show_segmentation(self, title = 'Segmentation'):
        plt.figure(figsize=(10,10))
        plt.imshow(self.image)
        self._show_mask(self.mask, plt.gca())
        self._show_points(self.input_point, self.input_label, plt.gca())
        plt.title(f"{title}, Score: {self.score:.3f}", fontsize=18)
        plt.axis('off')

    def save_2D_mask_plot(self, output_dir, output_file):
        self.show_segmentation(output_file)
        plt.savefig(os.path.join(output_dir, f"{output_file}.png"), bbox_inches='tight')
        plt.close()

    def apply(self, in_path, output_dir):
        import torch
        from segment_anything import sam_model_registry, SamPredictor

        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        input_proxy = nib.load(in_path)
        
        if len(input_proxy.shape) < 2:
            raise ValueError('Input file needs to be, at least a 2D Nifti file')
        elif len(input_proxy.shape) == 2:
            input_slice = np.asanyarray(input_proxy.dataobj)
        else:
            print('Input file is >2D. Using the first slice of the first volume')
            input_slice = self._get_2d_slice(input_proxy.dataobj)

        # If the input is complex, convert to magnitude
        if self.complex2magnitude:
            input_slice = np.abs(input_slice)

        # Apply filter
        if self.filter_func:
            input_slice = self.filter_func(input_slice)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry[self.model_type](checkpoint = self.sam_checkpoint)
        sam.to(device)

        predictor = SamPredictor(sam)
        image = np.stack([input_slice, input_slice, input_slice], axis = -1) # Gray to RGB
        # Image to uint8
        image = (image - image.min()) / (image.max() - image.min()) * 255
        image = image.astype(np.uint8)
        predictor.set_image(image)

        masks, scores, logits = predictor.predict(
            point_coords=self.input_point,
            point_labels=self.input_label,
            multimask_output=True)

        # Pick the mask with the highest score
        best_mask = masks[scores.argmax()].astype(np.uint8)

        self.mask = best_mask
        self.image = image
        self.score = scores.max()

        # 3D mask - Expand to 3D
        if len(input_proxy.shape) > 2:
            best_mask = np.expand_dims(best_mask, axis = 2)

        output_path =  self.get_output_name(in_path, output_dir, self.bids_label, self.bids_desc)
        nii = nib.Nifti1Image(best_mask, affine = input_proxy.affine, header = input_proxy.header)
        nib.save(nii, output_path)
        return output_path
    
class MaskSAM2D_interactive(MaskSAM2D):
    """ Class wrapper for Segment Anything Model (SAM) mask with interactive plotting
    
    References
    ----------
    [1]
    """

    def __init__(self, model_type = None, sam_checkpoint = None, complex2magnitude = False, bids_label = None, bids_desc = None, filter_func = None) -> None:
        super().__init__(None, None, model_type, sam_checkpoint, complex2magnitude, bids_label, bids_desc, filter_func)

    def start_interactive_figure(self):
        # Initialize lists
        label_1 = []
        label_2 = []

        # Initialize list of points
        points = []

        def onclick(event):
            if event.button == 1:  # Left click
                label_1.append([event.xdata, event.ydata])
                color = 'red'
            elif event.button == 3:  # Right click
                label_2.append([event.xdata, event.ydata])
                color = 'blue'
            point = plt.scatter(event.xdata, event.ydata, color=color)
            points.append(point)
            plt.draw()

        def onkey(event):
            """ Clear points when pressing 'c' """
            if event.key == 'c':
                for point in self.points:
                    point.remove()
                points.clear()
                plt.draw()
                label_1 = []
                label_2 = []
        
        fig       = plt.figure()
        cid_click = fig.canvas.mpl_connect('button_press_event', onclick)
        cid_key   = fig.canvas.mpl_connect('key_press_event', onkey)
        plt.imshow(self.image, cmap='gray')
        plt.show()

        # Use the points as inputs for the segmentation algorithm
        self.input_point = np.array(label_1 + label_2)
        self.input_label = np.r_[np.ones(len(label_1)), np.zeros(len(label_2))]

        if len(self.input_point) == 0:
            raise ValueError("No points selected. Please try again")

    def apply(self, in_path, output_dir):
        import torch
        from segment_anything import sam_model_registry, SamPredictor

        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        input_proxy = nib.load(in_path)
        
        if len(input_proxy.shape) < 2:
            raise ValueError('Input file needs to be, at least a 2D Nifti file')
        elif len(input_proxy.shape) == 2:
            input_slice = np.asanyarray(input_proxy.dataobj)
        else:
            print('Input file is >2D. Using the first slice of the first volume')
            input_slice = self._get_2d_slice(input_proxy.dataobj)

        # If the input is complex, convert to magnitude
        if self.complex2magnitude:
            input_slice = np.abs(input_slice)

        # Apply filter
        if self.filter_func:
            input_slice = self.filter_func(input_slice)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry[self.model_type](checkpoint = self.sam_checkpoint)
        sam.to(device)

        predictor = SamPredictor(sam)
        image = np.stack([input_slice, input_slice, input_slice], axis = -1) # Gray to RGB
        # Image to uint8
        image = (image - image.min()) / (image.max() - image.min()) * 255
        image = image.astype(np.uint8)
        self.image = image

        self.start_interactive_figure()
        predictor.set_image(image)

        masks, scores, logits = predictor.predict(
            point_coords=self.input_point,
            point_labels=self.input_label,
            multimask_output=True)

        # Pick the mask with the highest score
        best_mask = masks[scores.argmax()].astype(np.uint8)

        self.mask = best_mask
        self.score = scores.max()

        while True:
            self.show_segmentation('Segmentation')
            plt.show()
            
            try_again = input("Do you want to try again? (N/y): ")
            if try_again.lower() != 'y':
                break
            
            mask_input = logits[np.argmax(scores), :, :]
            self.start_interactive_figure()
            masks, scores, logits = predictor.predict(
                point_coords=self.input_point,
                point_labels=self.input_label,
                mask_input=mask_input[None, :, :], # Use the previous mask as input
                multimask_output=True)

            self.mask = best_mask
            self.score = scores.max()

        # 3D mask - Expand to 3D
        if len(input_proxy.shape) > 2:
            best_mask = np.expand_dims(best_mask, axis = 2)

        output_path =  self.get_output_name(in_path, output_dir, self.bids_label, self.bids_desc)
        nii = nib.Nifti1Image(best_mask, affine = input_proxy.affine, header = input_proxy.header)
        nib.save(nii, output_path)
        return output_path

class MaskDipy(Mask):
    '''Class wrapper for dipy.segment.mask.median_otsu'''

    def __init__(self, vol_idx=None, median_radius=4, numpass=4, autocrop=False, dilate=None, five_d_index=None, bids_label = None, bids_desc = None):
        self.vol_idx = vol_idx
        self.mean_radius = median_radius
        self.numpass = numpass
        self.autocrop = autocrop
        self.dilate = dilate
        self.five_d_index = five_d_index
        self.bids_label = bids_label
        self.bids_desc = bids_desc
        
    def get_parameters(self):
        params = copy.deepcopy(self.__dict__)
        return params
    
    def apply(self, in_path, output_dir):
        '''
        Run the method

        Parameters
        ----------
        in_path : str
            Input file - Needs to be a 3D, 4D or 5D nifti file.
            5D requires five_d_index to be specified.
        output_dir : str
            Output directory
        mask_name : str
            Optional. File name for the mask. Default: mask.nii.gz

        Returns
        -------
        output_file : str
            File path to the output file
        '''
        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        input_proxy = nib.load(in_path)
        
        if len(input_proxy.shape) < 3:
            raise ValueError('Input file needs to be a 3D or 4D Nifti file')
        if len(input_proxy.shape) == 5:
            if self.five_d_index is None:
                raise ValueError('Input file is 5D. Please specify the volume index to be used with five_d_index')
            else:
                input_volume = np.asanyarray(input_proxy.dataobj)[..., self.five_d_index]
        else:
            input_volume = np.asanyarray(input_proxy.dataobj)

        _, mask = median_otsu(input_volume, self.vol_idx, self.mean_radius, self.numpass, self.autocrop, self.dilate)

        output_path =  self.get_output_name(in_path, output_dir, self.bids_label, self.bids_desc)
        nii = nib.Nifti1Image(mask, affine = None, header = input_proxy.header)
        nib.save(nii, output_path)
        return output_path