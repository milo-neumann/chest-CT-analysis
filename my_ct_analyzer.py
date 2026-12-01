# Required libraries.
import os
import sys
import SimpleITK as sitk


# Importing required functions from segmentations and quantification files in the pipeline.
from my_segmentation import lungs_and_ggo_masks
from my_quantification import lungs_and_ggo_quantification


def ct_vol_loader(dicom_vol):
    """
    This function loads the CT-volume (input) from the IDC folder 
    and returns a 3D SimpleITK image. 
    ADDITION(Nov.28,26): It can also take .mha format files as an input. 
    Team-mate(MILO)'s registered CT-Vol files are going to be in .mha format
    """
    # For input files in .mha format.
    if dicom_vol.endswith(".mha"):
        ct_vol = sitk.ReadImage(dicom_vol)
        return ct_vol

    # get DICOM series inside the IDC folder.
    dicom_series = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_vol)

    if not dicom_series:
        raise ValueError("DICOM series not found in the folder!")

    # Get all DICOM files from the first series.
    dicom_files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        dicom_vol,
        dicom_series[0]
    )

    # Create DICOM reader.
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(dicom_files)

    # Create 3D CT-volume.
    ct_vol = reader.Execute()
    return ct_vol

# main function excecutes the flow of the my-CT-analyzer


def main():

    # User provides a DICOM folder or MHA files (Registered MILO's files).
    if len(sys.argv) < 2:
        print("Usage: python my_ct_analyzer.py <ct_input> [output_folder]")
        return

    dicom_vol = sys.argv[1]

    print("\nGGO CT Segmentation and Quantification")
    print("----------------------------------------")

    # Load CT volume.
    print("\nLoading CT volume...")

    ct_vol = ct_vol_loader(dicom_vol)

    print("CT volume loaded successfully!")
    print("CT size:", ct_vol.GetSize())
    print("CT spacing:", ct_vol.GetSpacing())

    # Execute lungs and GGO segmentation.
    print("\nExecuting segmentation......")

    lungs_image, ggo_image, segmentation_data = lungs_and_ggo_masks(ct_vol)

    print("Segmentation completed successfully!!!")

    # Print segmentation algorithm data
    print("\nSegmentation data Details:")
    print("-----------------------")

    print("Connected components found:",
          segmentation_data["candidate_components"])

    print("Selected component IDs:",
          segmentation_data["retained_component_ids"])

    print("Lungs HU threshold:",
          segmentation_data["lungs_max_hu"])

    print("Gaussian smoothing sigma:",
          segmentation_data["smooth_sigma_mm"])

    # Execute quantification.
    print("\nExecuting quantification.....")

    results = lungs_and_ggo_quantification(
        lungs_image,
        ggo_image
    )

    print("Quantification completed successfully!!!")

    '''
    # Create folder to save results(Initial-Execution).
    os.makedirs("results/initial_execution", exist_ok=True)

    # Save lungs and GGO masks
    lungs_output = "results/initial_execution/lungs_mask.nrrd"
    ggo_output = "results/initial_execution/ggo_mask.nrrd"
    
    # CHANGED 
    # Create folder for refined segmentation results
    os.makedirs("results/refined_execution", exist_ok=True)

    # Save the refined lung and GGO masks
    lungs_output = "results/refined_execution/lungs_mask.nrrd"
    ggo_output = "results/refined_execution/ggo_mask.nrrd"
     
    
    CHANGED -> ROUND 3
    os.makedirs("results/refinement_round3", exist_ok=True)
    lungs_output = "results/refinement_round3/lungs_mask.nrrd"
    ggo_output = "results/refinement_round3/ggo_mask.nrrd"
    '''

    '''Rather than changing the folder name at every run, where masks 
        are being saved, the logic below will save each run with a new
        file name given by the user. 
        This will prevent algorithm to overwrite masks and save them indiviually
        for project refinement tracking.  
    '''
    # Choose a folder to save the masks
    if len(sys.argv) > 2:
        output_folder = sys.argv[2]
    else:
        output_folder = "results/test_run"

    os.makedirs(output_folder, exist_ok=True)

    lungs_output = os.path.join(output_folder, "lungs_mask.nrrd")
    ggo_output = os.path.join(output_folder, "ggo_mask.nrrd")

    # Prevent previously saved masks from being overwritten
    if os.path.exists(lungs_output) or os.path.exists(ggo_output):
        raise FileExistsError("Masks already saved! Choose a new folder.")

    sitk.WriteImage(
        lungs_image,
        lungs_output
    )

    sitk.WriteImage(
        ggo_image,
        ggo_output
    )

    print("\nSegmentation masks saved successfully!!!")

    # Print quantification results, accesing them from the dictionary
    # made in quantification function!
    print("\nQuantification Results:")
    print("-----------------------")

    print(
        "Lungs voxels:",
        results["lungs_voxels"]
    )

    print(
        "GGO voxels:",
        results["ggo_voxels"]
    )

    print(
        "Lung volume:",
        round(results["lungs_volume_in_ml"], 2),
        "mL"
    )

    print(
        "GGO volume:",
        round(results["ggo_volume_in_ml"], 2),
        "mL"
    )

    print(
        "GGO percentage:",
        round(results["ggo_percent"], 2),
        "%"
    )

    # Print saved masks file locations.
    print("\nSaved Masks Files")
    print("------------------")
    print("Lungs mask:", lungs_output)
    print("GGO mask:", ggo_output)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
