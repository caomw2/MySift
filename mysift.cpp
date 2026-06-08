#include "mysift.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cmw {
	namespace {

		constexpr int kMaxInterpolationSteps = 5;
		constexpr float kDescriptorClip = 0.2f;
		constexpr float kFloatEps = 1e-7f;

		int octaveFromKeyPoint(const cv::KeyPoint& kp) {
			return kp.octave & 255;
		}

		int layerFromKeyPoint(const cv::KeyPoint& kp) {
			return (kp.octave >> 8) & 255;
		}

		int packOctave(int octave, int layer) {
			return octave + (layer << 8);
		}

		float gaussianWeightFromSquaredDistance(float squared_distance, float sigma) {
			return std::exp(-squared_distance / (2.0f * sigma * sigma));
		}

		float magnitudeAt(const cv::Mat& image, int row, int col) {
			const float dx = image.at<float>(row, col + 1) - image.at<float>(row, col - 1);
			const float dy = image.at<float>(row - 1, col) - image.at<float>(row + 1, col);
			return std::sqrt(dx * dx + dy * dy);
		}

		float angleAt(const cv::Mat& image, int row, int col) {
			const float dx = image.at<float>(row, col + 1) - image.at<float>(row, col - 1);
			const float dy = image.at<float>(row - 1, col) - image.at<float>(row + 1, col);
			float angle = std::atan2(dy, dx) * 180.0f / static_cast<float>(CV_PI);
			if (angle < 0.0f) {
				angle += 360.0f;
			}
			return angle;
		}

		bool solveOffset(const cv::Matx33f& hessian, const cv::Vec3f& gradient, cv::Vec3f& offset) {
			const cv::Matx33f inverse = hessian.inv(cv::DECOMP_SVD);
			offset = -(inverse * gradient);
			return std::isfinite(offset[0]) && std::isfinite(offset[1]) && std::isfinite(offset[2]);
		}

		void smoothCircularHistogram(std::vector<float>& hist, int passes) {
			const int n = static_cast<int>(hist.size());
			std::vector<float> tmp(n);
			for (int pass = 0; pass < passes; ++pass) {
				for (int i = 0; i < n; ++i) {
					tmp[i] = (hist[(i - 1 + n) % n] + hist[i] + hist[(i + 1) % n]) / 3.0f;
				}
				hist.swap(tmp);
			}
		}

	} // namespace

	MySift::MySift(SiftOptions options) : options_(options) {
		if (options_.num_octave_layers < 1 ||
			options_.sigma <= 0.0 ||
			options_.contrast_threshold <= 0.0 ||
			options_.edge_threshold <= 0.0 ||
			options_.descriptor_width <= 0 ||
			options_.descriptor_hist_bins <= 0) {
			throw std::invalid_argument("Invalid SIFT options.");
		}
		gaussian_layers_ = options_.num_octave_layers + 3;
		k_ = std::pow(2.0, 1.0 / options_.num_octave_layers);
	}

	void MySift::detectAndCompute(const cv::Mat& image,
		std::vector<cv::KeyPoint>& keypoints,
		cv::Mat& descriptors) const {
		cv::Mat base = createBaseImage(image);
		const int octaves = computeOctaveCount(base);
		auto gaussian_pyramid = buildGaussianPyramid(base, octaves);
		auto dog_pyramid = buildDogPyramid(gaussian_pyramid);

		keypoints.clear();
		const float threshold = static_cast<float>(
			0.5 * options_.contrast_threshold / options_.num_octave_layers);

		for (int octave = 0; octave < octaves; ++octave) {
			const auto& dogs = dog_pyramid[octave];
			for (int layer = 1; layer <= options_.num_octave_layers; ++layer) {
				const cv::Mat& dog = dogs[layer];
				for (int row = 1; row < dog.rows - 1; ++row) {
					const float* ptr = dog.ptr<float>(row);
					for (int col = 1; col < dog.cols - 1; ++col) {
						if (std::abs(ptr[col]) <= threshold) {
							continue;
						}
						if (!isExtremum(dogs, layer, row, col, threshold)) {
							continue;
						}
						Candidate candidate;
						if (localizeExtremum(dog_pyramid, octave, layer, row, col, candidate)) {
							assignOrientations(gaussian_pyramid, candidate, keypoints);
						}
					}
				}
			}
		}

		std::sort(keypoints.begin(), keypoints.end(), [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
			if (a.pt.x != b.pt.x) {
				return a.pt.x < b.pt.x;
			}
			if (a.pt.y != b.pt.y) {
				return a.pt.y < b.pt.y;
			}
			if (a.size != b.size) {
				return a.size > b.size;
			}
			return a.angle < b.angle;
			});

		descriptors = buildDescriptors(gaussian_pyramid, keypoints);
	}

	std::vector<cv::KeyPoint> MySift::detect(const cv::Mat& image) const {
		std::vector<cv::KeyPoint> keypoints;
		cv::Mat descriptors;
		detectAndCompute(image, keypoints, descriptors);
		return keypoints;
	}

	cv::Mat MySift::compute(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints) const {
		cv::Mat base = createBaseImage(image);
		const int octaves = computeOctaveCount(base);
		auto gaussian_pyramid = buildGaussianPyramid(base, octaves);
		return buildDescriptors(gaussian_pyramid, keypoints);
	}

	cv::Mat MySift::createBaseImage(const cv::Mat& image) const {
		if (image.empty()) {
			throw std::invalid_argument("Input image is empty.");
		}

		cv::Mat gray;
		if (image.channels() == 1) {
			gray = image;
		}
		else {
			cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
		}

		cv::Mat gray_f;
		gray.convertTo(gray_f, CV_32F, 1.0 / 255.0);

		cv::Mat base;
		double sigma_diff = 0.0;
		if (options_.double_image_size) {
			cv::resize(gray_f, base, cv::Size(), 2.0, 2.0, cv::INTER_LINEAR);
			const double doubled_blur = options_.assumed_blur * 2.0;
			sigma_diff = std::sqrt(std::max(options_.sigma * options_.sigma -
				doubled_blur * doubled_blur, 0.01));
		}
		else {
			base = gray_f;
			sigma_diff = std::sqrt(std::max(options_.sigma * options_.sigma -
				options_.assumed_blur * options_.assumed_blur, 0.01));
		}

		cv::GaussianBlur(base, base, cv::Size(), sigma_diff, sigma_diff, cv::BORDER_REPLICATE);
		return base;
	}

	int MySift::computeOctaveCount(const cv::Mat& base) const {
		const int min_dim = std::min(base.cols, base.rows);
		int octaves = static_cast<int>(std::round(std::log2(static_cast<double>(min_dim)))) - 3;
		octaves = std::max(1, octaves);
		if (options_.max_octaves > 0) {
			octaves = std::min(octaves, options_.max_octaves);
		}
		return octaves;
	}

	std::vector<std::vector<cv::Mat>> MySift::buildGaussianPyramid(const cv::Mat& base, int octaves) const {
		std::vector<double> sigmas(gaussian_layers_);
		sigmas[0] = options_.sigma;
		for (int i = 1; i < gaussian_layers_; ++i) {
			const double sigma_prev = std::pow(k_, i - 1) * options_.sigma;
			const double sigma_total = sigma_prev * k_;
			sigmas[i] = std::sqrt(sigma_total * sigma_total - sigma_prev * sigma_prev);
		}

		std::vector<std::vector<cv::Mat>> pyramid(octaves);
		for (int octave = 0; octave < octaves; ++octave) {
			pyramid[octave].resize(gaussian_layers_);
			for (int layer = 0; layer < gaussian_layers_; ++layer) {
				if (octave == 0 && layer == 0) {
					pyramid[octave][layer] = base;
				}
				else if (layer == 0) {
					const cv::Mat& src = pyramid[octave - 1][options_.num_octave_layers];
					cv::resize(src, pyramid[octave][layer], cv::Size(src.cols / 2, src.rows / 2),
						0.0, 0.0, cv::INTER_NEAREST);
				}
				else {
					cv::GaussianBlur(pyramid[octave][layer - 1],
						pyramid[octave][layer],
						cv::Size(),
						sigmas[layer],
						sigmas[layer],
						cv::BORDER_REPLICATE);
				}
			}
		}
		return pyramid;
	}

	std::vector<std::vector<cv::Mat>> MySift::buildDogPyramid(
		const std::vector<std::vector<cv::Mat>>& gaussian_pyramid) const {
		std::vector<std::vector<cv::Mat>> dog_pyramid(gaussian_pyramid.size());
		for (size_t octave = 0; octave < gaussian_pyramid.size(); ++octave) {
			dog_pyramid[octave].resize(gaussian_layers_ - 1);
			for (int layer = 0; layer < gaussian_layers_ - 1; ++layer) {
				cv::subtract(gaussian_pyramid[octave][layer + 1],
					gaussian_pyramid[octave][layer],
					dog_pyramid[octave][layer],
					cv::noArray(),
					CV_32F);
			}
		}
		return dog_pyramid;
	}

	bool MySift::isExtremum(const std::vector<cv::Mat>& dog_octave,
		int layer,
		int row,
		int col,
		float threshold) const {
		const float value = dog_octave[layer].at<float>(row, col);
		if (std::abs(value) <= threshold) {
			return false;
		}

		if (value > 0.0f) {
			for (int dl = -1; dl <= 1; ++dl) {
				for (int dr = -1; dr <= 1; ++dr) {
					const float* ptr = dog_octave[layer + dl].ptr<float>(row + dr);
					for (int dc = -1; dc <= 1; ++dc) {
						if (dl == 0 && dr == 0 && dc == 0) {
							continue;
						}
						if (value <= ptr[col + dc]) {
							return false;
						}
					}
				}
			}
		}
		else {
			for (int dl = -1; dl <= 1; ++dl) {
				for (int dr = -1; dr <= 1; ++dr) {
					const float* ptr = dog_octave[layer + dl].ptr<float>(row + dr);
					for (int dc = -1; dc <= 1; ++dc) {
						if (dl == 0 && dr == 0 && dc == 0) {
							continue;
						}
						if (value >= ptr[col + dc]) {
							return false;
						}
					}
				}
			}
		}

		return true;
	}

	bool MySift::localizeExtremum(const std::vector<std::vector<cv::Mat>>& dog_pyramid,
		int octave,
		int layer,
		int row,
		int col,
		Candidate& candidate) const {
		const auto& dogs = dog_pyramid[octave];
		cv::Vec3f offset(0.0f, 0.0f, 0.0f);
		bool converged = false;

		for (int step = 0; step < kMaxInterpolationSteps; ++step) {
			const cv::Mat& prev = dogs[layer - 1];
			const cv::Mat& curr = dogs[layer];
			const cv::Mat& next = dogs[layer + 1];

			const float dx = (curr.at<float>(row, col + 1) - curr.at<float>(row, col - 1)) * 0.5f;
			const float dy = (curr.at<float>(row + 1, col) - curr.at<float>(row - 1, col)) * 0.5f;
			const float ds = (next.at<float>(row, col) - prev.at<float>(row, col)) * 0.5f;
			const cv::Vec3f gradient(dx, dy, ds);

			const float center = curr.at<float>(row, col);
			const float dxx = curr.at<float>(row, col + 1) + curr.at<float>(row, col - 1) - 2.0f * center;
			const float dyy = curr.at<float>(row + 1, col) + curr.at<float>(row - 1, col) - 2.0f * center;
			const float dss = next.at<float>(row, col) + prev.at<float>(row, col) - 2.0f * center;
			const float dxy = (curr.at<float>(row + 1, col + 1) -
				curr.at<float>(row + 1, col - 1) -
				curr.at<float>(row - 1, col + 1) +
				curr.at<float>(row - 1, col - 1)) * 0.25f;
			const float dxs = (next.at<float>(row, col + 1) -
				next.at<float>(row, col - 1) -
				prev.at<float>(row, col + 1) +
				prev.at<float>(row, col - 1)) * 0.25f;
			const float dys = (next.at<float>(row + 1, col) -
				next.at<float>(row - 1, col) -
				prev.at<float>(row + 1, col) +
				prev.at<float>(row - 1, col)) * 0.25f;

			const cv::Matx33f hessian(dxx, dxy, dxs,
				dxy, dyy, dys,
				dxs, dys, dss);

			if (!solveOffset(hessian, gradient, offset)) {
				return false;
			}

			if (std::abs(offset[0]) < 0.5f &&
				std::abs(offset[1]) < 0.5f &&
				std::abs(offset[2]) < 0.5f) {
				converged = true;
				break;
			}

			col += static_cast<int>(std::round(offset[0]));
			row += static_cast<int>(std::round(offset[1]));
			layer += static_cast<int>(std::round(offset[2]));

			if (layer < 1 || layer > options_.num_octave_layers ||
				row < 1 || row >= dogs[0].rows - 1 ||
				col < 1 || col >= dogs[0].cols - 1) {
				return false;
			}
		}

		if (!converged) {
			return false;
		}

		const cv::Mat& curr = dogs[layer];
		const cv::Mat& prev = dogs[layer - 1];
		const cv::Mat& next = dogs[layer + 1];
		const float dx = (curr.at<float>(row, col + 1) - curr.at<float>(row, col - 1)) * 0.5f;
		const float dy = (curr.at<float>(row + 1, col) - curr.at<float>(row - 1, col)) * 0.5f;
		const float ds = (next.at<float>(row, col) - prev.at<float>(row, col)) * 0.5f;
		const cv::Vec3f gradient(dx, dy, ds);
		const float contrast = curr.at<float>(row, col) + 0.5f * gradient.dot(offset);

		if (std::abs(contrast) * options_.num_octave_layers < options_.contrast_threshold) {
			return false;
		}

		const float center = curr.at<float>(row, col);
		const float dxx = curr.at<float>(row, col + 1) + curr.at<float>(row, col - 1) - 2.0f * center;
		const float dyy = curr.at<float>(row + 1, col) + curr.at<float>(row - 1, col) - 2.0f * center;
		const float dxy = (curr.at<float>(row + 1, col + 1) -
			curr.at<float>(row + 1, col - 1) -
			curr.at<float>(row - 1, col + 1) +
			curr.at<float>(row - 1, col - 1)) * 0.25f;

		const float trace = dxx + dyy;
		const float determinant = dxx * dyy - dxy * dxy;
		const float edge_ratio = static_cast<float>(options_.edge_threshold);
		if (determinant <= 0.0f ||
			trace * trace * edge_ratio >=
			(edge_ratio + 1.0f) * (edge_ratio + 1.0f) * determinant) {
			return false;
		}

		candidate.octave = octave;
		candidate.layer = layer;
		candidate.row = row;
		candidate.col = col;
		candidate.contrast = std::abs(contrast);
		candidate.size = static_cast<float>(
			options_.sigma * std::pow(2.0, octave + (layer + offset[2]) / options_.num_octave_layers) *
			(options_.double_image_size ? 1.0 : 2.0));
		return true;
	}

	void MySift::assignOrientations(const std::vector<std::vector<cv::Mat>>& gaussian_pyramid,
		const Candidate& candidate,
		std::vector<cv::KeyPoint>& keypoints) const {
		constexpr int bins = 36;
		std::vector<float> hist(bins, 0.0f);
		const cv::Mat& image = gaussian_pyramid[candidate.octave][candidate.layer];
		const float scale = static_cast<float>(
			options_.sigma * std::pow(k_, candidate.layer) * std::pow(2.0, candidate.octave));
		const float orientation_sigma = 1.5f * scale / static_cast<float>(1 << candidate.octave);
		const int radius = static_cast<int>(std::round(3.0f * orientation_sigma));

		for (int dr = -radius; dr <= radius; ++dr) {
			const int row = candidate.row + dr;
			if (row <= 0 || row >= image.rows - 1) {
				continue;
			}
			for (int dc = -radius; dc <= radius; ++dc) {
				const int col = candidate.col + dc;
				if (col <= 0 || col >= image.cols - 1) {
					continue;
				}
				const float mag = magnitudeAt(image, row, col);
				const float angle = angleAt(image, row, col);
				const float weight = gaussianWeightFromSquaredDistance(
					static_cast<float>(dr * dr + dc * dc), orientation_sigma);
				const int bin = cvRound(angle * bins / 360.0f) % bins;
				hist[bin] += weight * mag;
			}
		}

		smoothCircularHistogram(hist, 6);
		const float max_value = *std::max_element(hist.begin(), hist.end());
		if (max_value <= 0.0f) {
			return;
		}

		const float output_scale = options_.double_image_size ? 0.5f : 1.0f;
		for (int i = 0; i < bins; ++i) {
			const float prev = hist[(i - 1 + bins) % bins];
			const float curr = hist[i];
			const float next = hist[(i + 1) % bins];
			if (curr < 0.8f * max_value || curr < prev || curr < next) {
				continue;
			}

			const float denom = prev - 2.0f * curr + next;
			const float interp = std::abs(denom) > kFloatEps
				? 0.5f * (prev - next) / denom
				: 0.0f;
			float angle = 360.0f * (i + interp + 0.5f) / bins;
			if (angle < 0.0f) {
				angle += 360.0f;
			}

			if (angle >= 360.0f) {
				angle -= 360.0f;
			}

			cv::KeyPoint kp;
			kp.pt.x = candidate.col * static_cast<float>(1 << candidate.octave) * output_scale;
			kp.pt.y = candidate.row * static_cast<float>(1 << candidate.octave) * output_scale;
			kp.size = candidate.size;
			kp.angle = angle;
			kp.response = candidate.contrast;
			kp.octave = packOctave(candidate.octave, candidate.layer);
			keypoints.push_back(kp);
		}
	}

	cv::Mat MySift::buildDescriptors(const std::vector<std::vector<cv::Mat>>& gaussian_pyramid,
		const std::vector<cv::KeyPoint>& keypoints) const {
		const int descriptor_size = options_.descriptor_width * options_.descriptor_width *
			options_.descriptor_hist_bins;
		cv::Mat descriptors(static_cast<int>(keypoints.size()), descriptor_size, CV_32F);

		for (size_t i = 0; i < keypoints.size(); ++i) {
			cv::Mat row = descriptorForKeypoint(
				gaussian_pyramid[octaveFromKeyPoint(keypoints[i])][layerFromKeyPoint(keypoints[i])],
				keypoints[i]);
			row.copyTo(descriptors.row(static_cast<int>(i)));
		}

		return descriptors;
	}

	cv::Mat MySift::descriptorForKeypoint(const cv::Mat& image, const cv::KeyPoint& keypoint) const {
		const int width = options_.descriptor_width;
		const int bins = options_.descriptor_hist_bins;
		const int hist_width = width + 2;
		std::vector<float> hist(hist_width * hist_width * (bins + 2), 0.0f);

		const int octave = octaveFromKeyPoint(keypoint);
		const float octave_scale = static_cast<float>(1 << octave) *
			(options_.double_image_size ? 0.5f : 1.0f);
		const float x = keypoint.pt.x / octave_scale;
		const float y = keypoint.pt.y / octave_scale;
		const float angle = keypoint.angle * static_cast<float>(CV_PI) / 180.0f;
		const float cos_t = std::cos(angle);
		const float sin_t = std::sin(angle);
		const float bins_per_rad = bins / (2.0f * static_cast<float>(CV_PI));
		const float descriptor_scale = static_cast<float>(
			options_.descriptor_magnification * keypoint.size / octave_scale);
		const int radius = static_cast<int>(
			std::round(descriptor_scale * std::sqrt(2.0) * (width + 1) * 0.5));
		const float exp_denom = width * width * 0.5f;

		for (int dr = -radius; dr <= radius; ++dr) {
			for (int dc = -radius; dc <= radius; ++dc) {
				const float rot_col = (dc * cos_t + dr * sin_t) / descriptor_scale;
				const float rot_row = (-dc * sin_t + dr * cos_t) / descriptor_scale;
				const float row_bin = rot_row + width / 2.0f - 0.5f;
				const float col_bin = rot_col + width / 2.0f - 0.5f;

				if (row_bin <= -1.0f || row_bin >= width ||
					col_bin <= -1.0f || col_bin >= width) {
					continue;
				}

				const int row = cvRound(y + dr);
				const int col = cvRound(x + dc);
				if (row <= 0 || row >= image.rows - 1 || col <= 0 || col >= image.cols - 1) {
					continue;
				}

				float mag = magnitudeAt(image, row, col);
				float theta = angleAt(image, row, col) * static_cast<float>(CV_PI) / 180.0f - angle;
				while (theta < 0.0f) {
					theta += 2.0f * static_cast<float>(CV_PI);
				}
				while (theta >= 2.0f * static_cast<float>(CV_PI)) {
					theta -= 2.0f * static_cast<float>(CV_PI);
				}

				const float orientation_bin = theta * bins_per_rad;
				const float weight = std::exp(-(rot_row * rot_row + rot_col * rot_col) / exp_denom);
				mag *= weight;

				const int r0 = static_cast<int>(std::floor(row_bin));
				const int c0 = static_cast<int>(std::floor(col_bin));
				const int o0 = static_cast<int>(std::floor(orientation_bin));
				const float r_frac = row_bin - r0;
				const float c_frac = col_bin - c0;
				const float o_frac = orientation_bin - o0;

				for (int rb = 0; rb <= 1; ++rb) {
					const int rbin = r0 + rb + 1;
					if (rbin <= 0 || rbin >= hist_width - 1) {
						continue;
					}
					const float rw = rb ? r_frac : 1.0f - r_frac;
					for (int cb = 0; cb <= 1; ++cb) {
						const int cbin = c0 + cb + 1;
						if (cbin <= 0 || cbin >= hist_width - 1) {
							continue;
						}
						const float cw = cb ? c_frac : 1.0f - c_frac;
						for (int ob = 0; ob <= 1; ++ob) {
							int obin = (o0 + ob) % bins;
							if (obin < 0) {
								obin += bins;
							}
							const float ow = ob ? o_frac : 1.0f - o_frac;
							const int idx = ((rbin * hist_width + cbin) * (bins + 2)) + obin + 1;
							hist[idx] += rw * cw * ow * mag;
						}
					}
				}
			}
		}

		cv::Mat descriptor(1, width * width * bins, CV_32F);
		float* dst = descriptor.ptr<float>(0);
		int out = 0;
		for (int r = 1; r <= width; ++r) {
			for (int c = 1; c <= width; ++c) {
				for (int b = 0; b < bins; ++b) {
					dst[out++] = hist[((r * hist_width + c) * (bins + 2)) + b + 1];
				}
			}
		}

		float norm = std::sqrt(descriptor.dot(descriptor));
		if (norm > kFloatEps) {
			descriptor /= norm;
		}

		float* values = descriptor.ptr<float>(0);
		for (int i = 0; i < descriptor.cols; ++i) {
			values[i] = std::min(values[i], kDescriptorClip);
		}

		norm = std::sqrt(descriptor.dot(descriptor));
		if (norm > kFloatEps) {
			descriptor /= norm;
		}

		descriptor *= 512.0f;
		values = descriptor.ptr<float>(0);

		for (int i = 0; i < descriptor.cols; ++i) {
			values[i] = std::min(values[i], 255.0f);
		}

		return descriptor;
	}

} // namespace custom_sift
