# Required Libraries
import numpy as np
import SimpleITK as sitk


def lungs_and_ggo_quantification(lungs_image, ggo_image):
    '''This function take input as lungs and ggo image. These inputs also contain
      medical ct-volume spacing info preserved in the segmentation algorithm. It will compute 
      percentage of ggo-voxels in lungs-voxels. It will return a dictionary of quatification 
      results for easy printing.
    '''
    # Lungs-mask and ggo-mask should have same image-dimension as preserved medical ct-image.
    if lungs_image.GetSize() != ggo_image.GetSize():
        raise ValueError("Lungs and GGO masks have different image-dimension!")

    # Lungs-mask and ggo-mask should have same image-spacing as preserved medical ct-image.
    if not np.allclose(lungs_image.GetSpacing(), ggo_image.GetSpacing()):
        raise ValueError("Lung and GGO masks have different image-spacing")

    # lungs ang ggo masks will contain boolean numpy-arrays after converting lungs and ggo
    # images to numpy arrays. Boolean numpy-arrays will help algorithm to select true-value voxels
    # for both lungs and ggo candidates.
    lungs_mask = sitk.GetArrayFromImage(lungs_image) > 0
    ggo_mask = sitk.GetArrayFromImage(ggo_image) > 0

    # ggo-voxels should be inside lungs-voxels. Otherwise outside lungs voxels will be
    # calculated. This step is significantly important to avoid confusing errors.
    outside_ggo_mask = ggo_mask & ~lungs_mask
    outside_ggo_voxels = np.count_nonzero(outside_ggo_mask)

    if outside_ggo_voxels > 0:
        raise ValueError("GGO mask can't contain voxels outside the lungs!")

    # Count lung and GGO voxels
    lungs_voxels = np.count_nonzero(lungs_mask)
    if lungs_voxels == 0:
        raise ValueError("No lungs voxels in the mask!")
    ggo_voxels = np.count_nonzero(ggo_mask)

    # get spatial-spacing preserved in lungs-image in mm3
    spatial_spacing = lungs_image.GetSpacing()

    voxel_volume_in_mm3 = (
        spatial_spacing[0] *  # x-dimention
        spatial_spacing[1] *  # y-dimention
        spatial_spacing[2]    # z-dimention
    )                         # x * y * z = mm3.

    # Compute total volumes of lungs and ggo in ml.
    lungs_volume_in_ml = lungs_voxels * voxel_volume_in_mm3 / 1000
    ggo_volume_in_ml = ggo_voxels * voxel_volume_in_mm3 / 1000

    # Compute percentage of ggo voxels inside lungs voxels.
    ggo_percent_in_lungs = (ggo_voxels / lungs_voxels) * 100

    # Dictionary of quantified results for easy acess/printing.
    results = {
        "lungs_voxels": lungs_voxels,
        "ggo_voxels": ggo_voxels,
        "lungs_volume_in_ml": lungs_volume_in_ml,
        "ggo_volume_in_ml": ggo_volume_in_ml,
        "ggo_percent": ggo_percent_in_lungs
    }

    return results


def dice_overlap_between_numpy_masks(mask_algorithm1, mask_algorithm2):
    """
    This function will calculate Dice overlap between two binary NumPy masks generated 
    by my algorithm and group-member algorithm for segmentation similarity. 
    Dice value ranges from 0 to 1.
    """

    # Convert both masks into Boolean NumPy arrays. This will help algorithm to count true-value voxels.
    mask_algorithm1 = np.asarray(mask_algorithm1, dtype=bool)
    mask_algorithm2 = np.asarray(mask_algorithm2, dtype=bool)

    # Verifying both masks dimensions, they should have same dimensions; error otherwise!
    if mask_algorithm1.shape != mask_algorithm2.shape:
        raise ValueError("Masks don't have same dimensions!")

    # Count True-value voxels in each mask.
    mask_algorithm1_voxels = np.count_nonzero(mask_algorithm1)
    mask_algorithm2_voxels = np.count_nonzero(mask_algorithm2)

    # If both masks have no-true-value voxels, they have same dimensions(100% match).
    if mask_algorithm1_voxels == 0 and mask_algorithm2_voxels == 0:
        return 1.0

    # Find voxels that have True-value in both masks.
    overlap_between_masks = mask_algorithm1 & mask_algorithm2

    # get overlapping voxels.
    overlapping_voxels = np.count_nonzero(overlap_between_masks)

    # Compute Dice overlap.
    dice_overlap = (
        2 * overlapping_voxels
        / (mask_algorithm1_voxels + mask_algorithm2_voxels)
    )

    return dice_overlap
