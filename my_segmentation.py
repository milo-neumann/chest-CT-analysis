# Required libraries
import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk


# Functions to develop candidate lung and GGO segmentations.

def binary_mask_into_simpleITKimage(array_zyx, original_image):
    '''This function takes binary mask as an input and converts it into simpleITK image
    according to the original image spatial context. 
    '''
    simpleITK_image = sitk.GetImageFromArray(
        np.asarray(array_zyx, dtype=np.uint8))
    simpleITK_image.CopyInformation(original_image)
    return simpleITK_image


def isolate_patient_body(ct_zyx, tissue_min_hu=-600):
    '''This function selects the intensity values higher than minimum HU value to target the tissue.
    Then closes gaps in that tissue region by applying morphological closing (dialation followed
    by erosion) and finally selects the largest region by using connected-component-labelling.
    '''
    body_region = np.zeros(ct_zyx.shape, dtype=bool)

    for slice_index, slice_region in enumerate(ct_zyx):
        tissue = slice_region > tissue_min_hu  # thresholding
        # morphological closing
        tissue = ndi.binary_closing(
            tissue, structure=np.ones((5, 5), dtype=bool))
        # Connected-component-labelling
        region, num = ndi.label(tissue)
        if num == 0:
            continue
        sizes = np.bincount(region.ravel())
        # This prevents algorithm to select background as largest region.
        sizes[0] = 0
        largest = (region == int(np.argmax(sizes)))
        body_region[slice_index] = ndi.binary_fill_holes(largest)

    return body_region


def lungs_and_ggo_masks(ct_vol, gaussian_sigma=1.0, lungs_hu=-300,
                        ggo_min=-700, ggo_max=-250):

    # Validate GGO threshold range
    if ggo_min >= ggo_max:
        raise ValueError("Invalid GGO threshold range")
    if gaussian_sigma < 0:
        raise ValueError("Gaussian sigma cannot be negative")
    #  Apply Gaussian smoothing
    if gaussian_sigma > 0:
        # Convert CT image into float32
        ct_float = sitk.Cast(ct_vol, sitk.sitkFloat32)

        # get Gaussian variance
        v = gaussian_sigma ** 2
        # Apply smoothing
        smoothed_ct = sitk.DiscreteGaussian(
            ct_float,
            variance=v
        )
    else:
        # If gaussian_sigma = 0, skip smoothing
        smoothed_ct = ct_vol

    # Convert original CT into a NumPy array
    original_image = sitk.GetArrayFromImage(ct_vol)
    # Convert smoothed CT into a NumPy array
    smoothed_image = sitk.GetArrayFromImage(smoothed_ct)
    # Generate the patient's body mask
    body_region = isolate_patient_body(original_image, tissue_min_hu=-600)

    # Detect lungs voxels using HU values
    air_in_lungs = (
        (smoothed_image >= -1050) &
        (smoothed_image <= lungs_hu) &
        body_region
    )

    # Connected-component-labelling:Label connected regions in the 3D image
    connectivity = ndi.generate_binary_structure(3, 1)

    labels, num_of_regions = ndi.label(
        air_in_lungs,
        structure=connectivity
    )

    if num_of_regions == 0:
        raise RuntimeError("Lungs not detected!")

    # get size of each connected region
    # this returns a 1D numpy array
    size_of_region = np.bincount(labels.ravel())

    # This will make region at [0] = 0,
    # because thats the background, dont need it!
    size_of_region[0] = 0

    # Sorting regions from largest to smallest
    sorted_regions = np.flip(np.argsort(size_of_region))

    # Pick two largest regions from sorted regions and store in a list
    largest_regions = []
    for region in sorted_regions[:2]:
        if region > 0:
            if size_of_region[region] >= 100:
                largest_regions.append(int(region))

    # Exception! if lungs and ggo not appended into list
    if len(largest_regions) == 0:
        raise RuntimeError("Lungs not detected!")

    # Create lungs mask from largest regions
    lungs_mask = np.isin(labels, largest_regions)

    # Apply morphological closing
    # Structuring element's z-component is set to 1 so that closing operation can
    # use the x and y neighbors only.
    closing_structure_element = np.ones((1, 5, 5), dtype=bool)  # Z,Y,X

    lungs_mask = ndi.binary_closing(
        lungs_mask,
        structure=closing_structure_element
    )

    # Replacing each slice with its hole-filled version.
    for slice_index in range(lungs_mask.shape[0]):
        lungs_mask[slice_index] = ndi.binary_fill_holes(
            lungs_mask[slice_index]
        )

    # OLD algorithm -> ARTIFACTS (unwanted Trachea and GGO tiny regions)
    # This prevents selecting of regions outside the body
    # lungs_mask = lungs_mask & body_region

    # REFINED
    # Remove a thin layer from the outer body boundary.
    # This helps reduce unwanted segmentation near the skin.

    inner_body_region = ndi.binary_erosion(
        body_region,
        structure=np.ones((1, 5, 5), dtype=bool)
    )

    # This will keep the scope of selecting to inner-body regions
    lungs_mask = lungs_mask & inner_body_region

    # REFINED (Removed tracea region for precise lungs segmentation)
    # Removing  small ARTIFACTS  near the image center -> Potential unwanted Trachea voxels
    image_center_x = lungs_mask.shape[2] / 2
    for slice_index in range(lungs_mask.shape[0]):
        slice_mask = lungs_mask[slice_index]
        regions, num_of_slice = ndi.label(slice_mask)
        for region_id in range(1, num_of_slice + 1):
            y_coordinate, x_coordinate = np.where(regions == region_id)

            if len(x_coordinate) == 0:
                continue

            region_size = len(x_coordinate)
            region_center_x_coordinate = np.mean(x_coordinate)
            region_width = np.max(x_coordinate) - np.min(x_coordinate) + 1

            # Identify relatively small regions near the midline.
            if (region_size < 3000
                and abs(region_center_x_coordinate - image_center_x) < 55
                    and region_width < 80):

                lungs_mask[slice_index][regions == region_id] = False

    # Final cleanup: keep the two largest 3D connected regions
    final_labels, final_count = ndi.label(
        lungs_mask,
        structure=ndi.generate_binary_structure(3, 1)
    )

    # Count voxels in each connected region
    final_sizes = np.bincount(final_labels.ravel())
    final_sizes[0] = 0  # Ignores background

    # Find the two largest regions
    largest_two_regions = np.argsort(final_sizes)[::-1][:2]

    # Remove any labels that contain zero voxels
    largest_two_regions = largest_two_regions[
        final_sizes[largest_two_regions] > 0
    ]

    if len(largest_two_regions) == 0:
        raise RuntimeError("No lungs regions found after cleanup!")

    # Keep only the selected lungs regions
    lungs_mask = np.isin(final_labels, largest_two_regions)

    # Generate the GGO candidate mask
    ggo_mask = (
        (smoothed_image >= ggo_min) &
        (smoothed_image <= ggo_max) &
        lungs_mask
    )
    # REFINMENT (removed GGO unwanted regions)
    # Removing unwanted tiny ARTIFACTS to get precise GGO segmentation (Refinement)
    # Label all connected GGO regions in 3D
    ggo_labels, ggo_count = ndi.label(
        ggo_mask,
        structure=ndi.generate_binary_structure(3, 1)
    )

    # Count voxels in each region
    ggo_sizes = np.bincount(ggo_labels.ravel())

    # Ignore Unwanted background
    ggo_sizes[0] = 0

    # Select regions containing at least 20 voxels
    selected_ggo_regions = np.flatnonzero(ggo_sizes >= 20)

    # Keep only the selected regions
    ggo_mask = np.isin(ggo_labels, selected_ggo_regions)

    # Convert NumPy masks to SimpleITK images.
    lungs_image = binary_mask_into_simpleITKimage(
        lungs_mask, ct_vol
    )

    ggo_image = binary_mask_into_simpleITKimage(
        ggo_mask, ct_vol
    )

    # Segmentation-algorithm data
    segmentation_data = {
        "candidate_components": int(num_of_regions),
        "retained_component_ids": largest_regions,
        "smooth_sigma_mm": float(gaussian_sigma),
        "lungs_max_hu": float(lungs_hu),
        "ggo_min_hu": float(ggo_min),
        "ggo_max_hu": float(ggo_max),
        "warning": "Preliminary segmentation only; requires validation."
    }

    # Return masks and segmentation-data
    return lungs_image, ggo_image, segmentation_data
