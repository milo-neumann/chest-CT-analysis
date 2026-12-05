/*
 * Registration Validation version 2.0 (Using MSD and NCC metrics)
 * Method: Compare two CT volumes (fixed and moving) before and after registration
 * Input: two folders containing DICOM series (fixed and moving), or two MHA files
 * Output: Mean Square Distance (MSD) and Normalized Cross-Correlation (NCC)
 * Purpose: Quantify the similarity between the fixed and moving images
 */
#include <itkImage.h>
#include <itkImageFileReader.h>
#include <itkImageSeriesReader.h>
#include <itkGDCMImageIO.h>
#include <itkGDCMSeriesFileNames.h>
#include <itkImageRegionConstIterator.h>
#include <itkLinearInterpolateImageFunction.h>

#include <filesystem>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <cmath>

namespace fs = std::filesystem;

using ImageType = itk::Image<float, 3>;

using InterpolatorType =
itk::LinearInterpolateImageFunction<ImageType, double>;

// store validation results
struct ValidationResults {
    double msd;
    double ncc;
};

// read DICOM folder or MHA file
ImageType::Pointer ReadImage(const fs::path& path) {
    ImageType::Pointer image;
    // check if the path is a directory (DICOM series) or a file (MHA)
    if (fs::is_directory(path)) {
        auto names = itk::GDCMSeriesFileNames::New();

        names->SetUseSeriesDetails(true);
        names->SetDirectory(path.string());

        auto uids = names->GetSeriesUIDs();

        if (uids.size() != 1) {
            throw std::runtime_error(
                "DICOM folder must contain exactly one series.");
        }

        // get the file names for the series
        auto reader =
            itk::ImageSeriesReader<ImageType>::New();
        reader->SetImageIO(itk::GDCMImageIO::New());
        reader->SetFileNames(
            names->GetFileNames(uids.front()));

        reader->Update();
        image = reader->GetOutput();
        image->DisconnectPipeline();
    }
    // if the path is a file, read it as an MHA image
    else {
        auto reader =
            itk::ImageFileReader<ImageType>::New();

        reader->SetFileName(path.string());
        reader->Update();

        image = reader->GetOutput();
        image->DisconnectPipeline();
    }

    std::cout << "Loaded: " << path << "\n";

    std::cout << "Dimensions: "
        << image->GetLargestPossibleRegion().GetSize()
        << "\n";

    return image;
}


// Calculate MSD and NCC
ValidationResults CalculateMetrics(
    ImageType* fixed,
    ImageType* moving,
    ImageType* mask) {
    auto interpolator = InterpolatorType::New();
    interpolator->SetInputImage(moving);

    auto maskInterpolator = InterpolatorType::New();

    if (mask != nullptr) {
        maskInterpolator->SetInputImage(mask);
    }

    itk::ImageRegionConstIterator<ImageType> fixedIt(
        fixed,
        fixed->GetLargestPossibleRegion());

    // MSD accumulator
    double squaredDifferenceSum = 0.0;

    // NCC accumulators
    double productSum = 0.0;
    double fixedSquaredSum = 0.0;
    double movingSquaredSum = 0.0;

    size_t count = 0;

    const auto totalVoxels =
        fixed->GetLargestPossibleRegion()
        .GetNumberOfPixels();

    for (fixedIt.GoToBegin();
        !fixedIt.IsAtEnd();
        ++fixedIt) {
        // get the physical location of the fixed voxel
        ImageType::PointType point;

        fixed->TransformIndexToPhysicalPoint(
            fixedIt.GetIndex(), point);

        // skip locations outside the comparison image
        if (!interpolator->IsInsideBuffer(point)) {
            continue;
        }

        // exclude artificial padding when a mask exists.
        if (mask != nullptr) {
            if (!maskInterpolator->IsInsideBuffer(point)) {
                continue;
            }

            double validity =
                maskInterpolator->Evaluate(point);

            if (!std::isfinite(validity) ||
                validity < 0.999999) {
                continue;
            }
        }

        double fixedValue = fixedIt.Get();

        double movingValue =
            interpolator->Evaluate(point);

        if (!std::isfinite(fixedValue) ||
            !std::isfinite(movingValue)) {
            continue;
        }

        // MSD: subtract, square, and accumulate
        double difference = fixedValue - movingValue;

        squaredDifferenceSum += difference * difference;

        // NCC: accumulate products and squared intensities
        productSum += fixedValue * movingValue;

        fixedSquaredSum += fixedValue * fixedValue;

        movingSquaredSum += movingValue * movingValue;

        count++;
    }

    if (count == 0) {
        throw std::runtime_error(
            "No valid overlapping voxels found.");
    }

    // calculate final MSD
    double msd = squaredDifferenceSum / count;

    // calculate final NCC
    double denominator =
        std::sqrt(fixedSquaredSum * movingSquaredSum);

    double ncc = 0.0;

    if (denominator > 0.0) {
        ncc = productSum / denominator;
    }
    else {
        // NCC is undefined if either image has zero energy
        ncc = std::nan("");
    }

    std::cout << "Voxels compared: "
        << count << "\n";

    std::cout << "Fixed volume coverage: "
        << 100.0 * count / totalVoxels
        << "%\n";

    return { msd, ncc };
}


// main validation
int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr
            << "Usage: <fixed-image> <comparison-image>\n";

        return 1;
    }

    try {
        fs::path fixedPath = argv[1];
        fs::path movingPath = argv[2];

        std::cout << "Reading fixed image...\n";
        auto fixed = ReadImage(fixedPath);

        std::cout << "Reading comparison image...\n";
        auto moving = ReadImage(movingPath);

        ImageType::Pointer mask = nullptr;

        // load corresponding validity mask if available
        if (!fs::is_directory(movingPath)) {
            fs::path maskPath =
                movingPath.parent_path() /
                (movingPath.stem().string() + "_valid.mha");

            if (fs::exists(maskPath)) {
                std::cout << "Reading validity mask...\n";
                mask = ReadImage(maskPath);
            }
            else if (movingPath.stem() == "rigid" ||
                movingPath.stem() == "demons") {
                throw std::runtime_error(
                    "Registered image is missing its validity mask.");
            }
            else {
                std::cout
                    << "No validity mask found. "
                    << "Using physical overlap only.\n";
            }
        }

        std::cout << "\nCalculating MSD and NCC...\n";

        // validate (calculate metrics)
        ValidationResults results = CalculateMetrics(
            fixed.GetPointer(),
            moving.GetPointer(),
            mask.GetPointer());

        std::cout << std::fixed
            << std::setprecision(4);

        std::cout << "\nMean Square Distance: "
            << results.msd << " HU^2\n";

        std::cout << std::setprecision(8);

        std::cout << "Normalized Cross-Correlation: "
            << results.ncc << "\n";

        return 0;
    }
    catch (const itk::ExceptionObject& error) {
        std::cerr << "ITK ERROR: " << error << "\n";
        return 1;
    }
    catch (const std::exception& error) {
        std::cerr << "ERROR: " << error << "\n";
        return 1;
    }
}