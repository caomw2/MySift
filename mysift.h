#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <vector>

namespace cmw {

struct SiftOptions {
    int num_octave_layers = 3;
    int max_octaves = 0;
    double sigma = 1.6;
    double assumed_blur = 0.5;
    double contrast_threshold = 0.04;
    double edge_threshold = 10.0;
    int descriptor_width = 4;
    int descriptor_hist_bins = 8;
    double descriptor_magnification = 3.0;
    bool double_image_size = true;
};

class MySift {
public:
    explicit MySift(SiftOptions options = {});

    void detectAndCompute(const cv::Mat& image,
                          std::vector<cv::KeyPoint>& keypoints,
                          cv::Mat& descriptors) const;

    std::vector<cv::KeyPoint> detect(const cv::Mat& image) const;
    cv::Mat compute(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints) const;

private:
    struct Candidate {
        int octave = 0;
        int layer = 0;
        int row = 0;
        int col = 0;
        float contrast = 0.0f;
        float size = 0.0f;
    };

    SiftOptions options_;
    double k_ = 0.0;
    int gaussian_layers_ = 0;

    cv::Mat createBaseImage(const cv::Mat& image) const;
    int computeOctaveCount(const cv::Mat& base) const;
    std::vector<std::vector<cv::Mat>> buildGaussianPyramid(const cv::Mat& base, int octaves) const;
    std::vector<std::vector<cv::Mat>> buildDogPyramid(
        const std::vector<std::vector<cv::Mat>>& gaussian_pyramid) const;

    bool isExtremum(const std::vector<cv::Mat>& dog_octave,
                    int layer,
                    int row,
                    int col,
                    float threshold) const;

    bool localizeExtremum(const std::vector<std::vector<cv::Mat>>& dog_pyramid,
                          int octave,
                          int layer,
                          int row,
                          int col,
                          Candidate& candidate) const;

    void assignOrientations(const std::vector<std::vector<cv::Mat>>& gaussian_pyramid,
                            const Candidate& candidate,
                            std::vector<cv::KeyPoint>& keypoints) const;

    cv::Mat buildDescriptors(const std::vector<std::vector<cv::Mat>>& gaussian_pyramid,
                             const std::vector<cv::KeyPoint>& keypoints) const;

    cv::Mat descriptorForKeypoint(const cv::Mat& image, const cv::KeyPoint& keypoint) const;
};

} // namespace custom_sift
