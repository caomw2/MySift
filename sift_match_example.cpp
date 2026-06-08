#include "mysift.h"

#include <opencv2/features2d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
	if (argc < 3) {
		std::cerr << "Usage: sift_match_example <image0> <image1> [output_matches.png]\n";
		return 2;
	}

	cv::Mat image0 = cv::imread(argv[1], cv::IMREAD_COLOR);
	cv::Mat image1 = cv::imread(argv[2], cv::IMREAD_COLOR);
	if (image0.empty() || image1.empty()) {
		std::cerr << "Failed to read input images.\n";
		return 1;
	}

	cmw::SiftOptions options;
	options.num_octave_layers = 3;
	options.contrast_threshold = 0.04;
	options.edge_threshold = 10.0;

	cmw::MySift sift(options);

	std::vector<cv::KeyPoint> keypoints0;
	std::vector<cv::KeyPoint> keypoints1;
	cv::Mat descriptors0;
	cv::Mat descriptors1;

	sift.detectAndCompute(image0, keypoints0, descriptors0);
	sift.detectAndCompute(image1, keypoints1, descriptors1);

	std::cout << "image0 keypoints: " << keypoints0.size() << "\n";
	std::cout << "image1 keypoints: " << keypoints1.size() << "\n";

	if (descriptors0.empty() || descriptors1.empty()) {
		std::cerr << "No descriptors were found.\n";
		return 1;
	}

	cv::BFMatcher matcher(cv::NORM_L2);
	std::vector<std::vector<cv::DMatch>> knn_matches;
	matcher.knnMatch(descriptors0, descriptors1, knn_matches, 2);

	std::vector<cv::DMatch> good_matches;
	for (const auto& pair : knn_matches) {
		if (pair.size() < 2) {
			continue;
		}
		if (pair[0].distance < 0.75f * pair[1].distance) {
			good_matches.push_back(pair[0]);
		}
	}

	/*std::sort(good_matches.begin(), good_matches.end(),
		[](const cv::DMatch& a, const cv::DMatch& b) {
			return a.distance < b.distance;
		});

	if (good_matches.size() > 500) {
		good_matches.resize(500);
	}
	*/
	std::cout << "good matches: " << good_matches.size() << "\n";

	cv::Mat visualization;
	cv::drawMatches(image0,
		keypoints0,
		image1,
		keypoints1,
		good_matches,
		visualization,
		cv::Scalar::all(-1),
		cv::Scalar::all(-1),
		std::vector<char>(),
		cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

	if (argc >= 4) {
		cv::imwrite(argv[3], visualization);

		cv::namedWindow("Matches", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);

		cv::imshow("Matches", visualization);
		cv::waitKey(-1);
		cv::destroyAllWindows();
	}
	else {
		cv::namedWindow("Matches", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);

		cv::imshow("Matches", visualization);
		cv::waitKey(-1);
		cv::destroyAllWindows();
	}

	return 0;
}
