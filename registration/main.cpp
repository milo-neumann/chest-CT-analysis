/*
 * CT registration version 2.50 (Using 50 iterations for Demons algorithm)
 * Method: Rigid registration followed by Demons registration
 * Ridid registration using Mattes Mutual Information metric and Regular Step Gradient Descent optimizer (up to 200 iterations)
 * Input: two folders containing DICOM series (fixed and moving), and an output folder
 * Output: rigidly registered image, demons registered image, and their corresponding validity masks
 * Purpose: Study various techniques for CT registration and it's impact on other image processes
 */

#include <itkCenteredTransformInitializer.h>
#include <itkDemonsRegistrationFilter.h>
#include <itkEuler3DTransform.h>
#include <itkGDCMImageIO.h>
#include <itkGDCMSeriesFileNames.h>
#include <itkImage.h>
#include <itkImageSeriesReader.h>
#include <itkImageFileWriter.h>
#include <itkImageRegistrationMethodv4.h>
#include <itkMattesMutualInformationImageToImageMetricv4.h>
#include <itkRegularStepGradientDescentOptimizerv4.h>
#include <itkRegistrationParameterScalesFromPhysicalShift.h>
#include <itkResampleImageFilter.h>
#include <itkWarpImageFilter.h>
#include <itkLinearInterpolateImageFunction.h>
#include <itkImageRegionIterator.h>
#include <itkVector.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

// experiment parameters (more detailed parameters can be set in rigid and demons functions)
constexpr unsigned int Dimension = 3;
constexpr unsigned int RigidIterations = 200;
constexpr unsigned int DemonsIterations = 50;
constexpr double DemonsSmoothing = 1.0;


// set ITK types
using ImageType = itk::Image<float, Dimension>;

using TransformType = itk::Euler3DTransform<double>;    // for rigid registration

using MetricType =
itk::MattesMutualInformationImageToImageMetricv4<       // for rigid 
    ImageType, ImageType>;

using OptimizerType =
itk::RegularStepGradientDescentOptimizerv4<double>;     // for rigid 

using RegistrationType =
itk::ImageRegistrationMethodv4<                         // for rigid 
    ImageType, ImageType, TransformType>;

using ResampleType =
itk::ResampleImageFilter<ImageType, ImageType>;         // for resampling images

using DisplacementFieldType =
itk::Image<itk::Vector<float, Dimension>, Dimension>;   // for Demons registration

using DemonsType =
itk::DemonsRegistrationFilter<
    ImageType, ImageType, DisplacementFieldType>;        // for Demons registration

using WarpType =
itk::WarpImageFilter<
    ImageType, ImageType, DisplacementFieldType>;       // for demons displacement field

using InterpolatorType =
itk::LinearInterpolateImageFunction<ImageType, double>;     // for demons displacement field


// read DICOM volume
ImageType::Pointer ReadSeries(const fs::path& folder) {
    auto names = itk::GDCMSeriesFileNames::New();
    names->SetUseSeriesDetails(true);
    names->SetDirectory(folder.string());

    // get the series UIDs in the folder
    auto uids = names->GetSeriesUIDs();

    if (uids.size() != 1) {
        throw std::runtime_error(
            "Folder must contain exactly one DICOM series: "
            + folder.string());
    }
    // get the file names for the series
    auto files = names->GetFileNames(uids.front());

    std::cout << "Found " << files.size()
        << " DICOM files." << std::endl;

    auto reader =
        itk::ImageSeriesReader<ImageType>::New();
    // read the DICOM files
    reader->SetImageIO(itk::GDCMImageIO::New());
    reader->SetFileNames(files);
    reader->Update();

    ImageType::Pointer image = reader->GetOutput();
    image->DisconnectPipeline();

    std::cout << "Loaded volume: "
        << image->GetLargestPossibleRegion().GetSize()
        << std::endl;

    return image;
}


// Write image
void WriteImage(ImageType* image, const fs::path& path) {
    auto writer =
        itk::ImageFileWriter<ImageType>::New();

    writer->SetFileName(path.string());
    writer->SetInput(image);
    writer->UseCompressionOn();
    writer->Update();

    std::cout << "Saved: " << path << std::endl;
}


// Create validity mask
ImageType::Pointer CreateValidityMask(ImageType* image) {
    auto mask = ImageType::New();

    mask->CopyInformation(image);
    mask->SetRegions(image->GetLargestPossibleRegion());
    mask->Allocate();

    // every voxel in the original volume is valid
    mask->FillBuffer(1.0f);

    return mask;
}


// Rigid registration
// Euler3DTransform includes rotation and translation, but no scaling or shearing
TransformType::Pointer RegisterRigid(
    ImageType* fixed,
    ImageType* moving) {
    std::cout << "\nStarting rigid registration..."
        << std::endl;

    auto transform = TransformType::New();

    // start with no rotation or translation
    transform->SetIdentity();

    // set the center of rotation to the fixed image center.
    auto region = fixed->GetLargestPossibleRegion();
    itk::ContinuousIndex<double, Dimension> centerIndex;

    // calculate the center index of the fixed image
    for (unsigned int i = 0; i < Dimension; i++) {
        centerIndex[i] = region.GetIndex()[i]
            + (region.GetSize()[i] - 1) / 2.0;
    }

    ImageType::PointType center;
    fixed->TransformContinuousIndexToPhysicalPoint(
        centerIndex, center);
    // set the center of rotation for the transform
    transform->SetCenter(center);

    auto metric = MetricType::New();
    metric->SetNumberOfHistogramBins(50);

    auto optimizer = OptimizerType::New();

    // rigid registration parameters 
    optimizer->SetNumberOfIterations(RigidIterations);
    optimizer->SetRelaxationFactor(0.7);
    optimizer->SetLearningRate(4.0);
    optimizer->SetMinimumStepLength(0.001);

    // built-in itk estimator for shift-based scales
    using ScalesEstimatorType =
        itk::RegistrationParameterScalesFromPhysicalShift<
        MetricType>;
    auto scalesEstimator = ScalesEstimatorType::New();

    scalesEstimator->SetMetric(metric);
    optimizer->SetScalesEstimator(scalesEstimator);

    auto registration = RegistrationType::New();

    registration->SetFixedImage(fixed);
    registration->SetMovingImage(moving);
    registration->SetInitialTransform(transform);
    registration->SetMetric(metric);
    registration->SetOptimizer(optimizer);
    registration->SetNumberOfLevels(1);
    registration->InPlaceOn();

    registration->Update();

    std::cout << "Rigid registration complete."
        << std::endl;

    std::cout << "Iterations: "
        << optimizer->GetCurrentIteration()
        << std::endl;

    std::cout << "Rotation (radians): "
        << transform->GetAngleX() << ", "
        << transform->GetAngleY() << ", "
        << transform->GetAngleZ()
        << std::endl;

    std::cout << "Translation (mm): "
        << transform->GetTranslation()
        << std::endl;

    std::cout << "Optimizer stop condition: "
        << optimizer->GetStopConditionDescription()
        << std::endl;

    return transform;
}


// resample image
ImageType::Pointer ResampleToFixed(
    ImageType* moving,
    ImageType* fixed,
    TransformType* transform,
    float paddingValue) {
    auto resampler = ResampleType::New();

    resampler->SetInput(moving);
    resampler->SetTransform(transform);
    resampler->SetReferenceImage(fixed);
    resampler->UseReferenceImageOn();

    resampler->SetInterpolator(InterpolatorType::New());
    resampler->SetDefaultPixelValue(paddingValue);

    resampler->Update();

    ImageType::Pointer image = resampler->GetOutput();
    image->DisconnectPipeline();

    return image;
}


// calculate Demons displacement field
DisplacementFieldType::Pointer RegisterDemons(
    ImageType* fixed,
    ImageType* rigidMoving) {
    std::cout << "\nStarting Demons registration..."
        << std::endl;

    std::cout << "Demons iterations: "
        << DemonsIterations << std::endl;

    std::cout << "Demons smoothing: "
        << DemonsSmoothing << std::endl;

    auto demons = DemonsType::New();

    demons->SetFixedImage(fixed);
    demons->SetMovingImage(rigidMoving);

    demons->SetNumberOfIterations(DemonsIterations);
    demons->SetStandardDeviations(DemonsSmoothing);

    demons->Update();

    // field needs to be used independently of the demons filter
    DisplacementFieldType::Pointer field =
        demons->GetOutput();
    field->DisconnectPipeline();

    std::cout << "Demons registration complete."
        << std::endl;

    return field;
}


// apply Demons displacement field
ImageType::Pointer WarpImage(
    ImageType* moving,
    ImageType* fixed,
    DisplacementFieldType* field,
    float paddingValue) {
    auto warp = WarpType::New();

    // set vector image as input for the warp filter
    warp->SetInput(moving);
    warp->SetDisplacementField(field);
    warp->SetOutputParametersFromImage(fixed);

    // use linear interpolation for the warped image
    warp->SetInterpolator(InterpolatorType::New());
    warp->SetEdgePaddingValue(paddingValue);
    warp->Update();

    ImageType::Pointer image = warp->GetOutput();
    image->DisconnectPipeline();

    return image;
}


// main ragistration
int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr
            << "Usage: <fixed-folder> <moving-folder> <output-folder>\n";

        return 1;
    }

    try {
        fs::path fixedFolder = argv[1];
        fs::path movingFolder = argv[2];
        fs::path outputFolder = argv[3];

        fs::create_directories(outputFolder);

        // load original CT volumes
        std::cout << "Reading fixed CT..." << std::endl;
        auto fixed = ReadSeries(fixedFolder);

        std::cout << "Reading moving CT..." << std::endl;
        auto moving = ReadSeries(movingFolder);

        // create a validity mask for the moving CT
        auto movingMask =
            CreateValidityMask(moving.GetPointer());

        // Stage 1: Rigid registration
        auto rigidTransform = RegisterRigid(
            fixed.GetPointer(),
            moving.GetPointer());

        auto rigid = ResampleToFixed(
            moving.GetPointer(),
            fixed.GetPointer(),
            rigidTransform.GetPointer(),
            -1000.0f);

        // apply the same transform to the validity mask
        // locations outside the original image become 0
        auto rigidMask = ResampleToFixed(
            movingMask.GetPointer(),
            fixed.GetPointer(),
            rigidTransform.GetPointer(),
            0.0f);

        WriteImage(
            rigid.GetPointer(),
            outputFolder / "rigid.mha");

        WriteImage(
            rigidMask.GetPointer(),
            outputFolder / "rigid_valid.mha");

        // Stage 2: Demons registration
        auto field = RegisterDemons(
            fixed.GetPointer(),
            rigid.GetPointer());

        auto demons = WarpImage(
            rigid.GetPointer(),
            fixed.GetPointer(),
            field.GetPointer(),
            -1000.0f);

        // apply the same deformation to the validity mask
        auto demonsMask = WarpImage(
            rigidMask.GetPointer(),
            fixed.GetPointer(),
            field.GetPointer(),
            0.0f);

        WriteImage(
            demons.GetPointer(),
            outputFolder / "demons.mha");

        WriteImage(
            demonsMask.GetPointer(),
            outputFolder / "demons_valid.mha");

        std::cout << "\nRegistration pipeline completed!"
            << std::endl;

        return 0;
    }
    catch (const itk::ExceptionObject& error) {
        std::cerr << "ITK ERROR: " << error << "\n";
        return 1;
    }
    catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << "\n";
        return 1;
    }
}