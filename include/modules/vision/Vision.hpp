#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

#define FACE_CASCADE_PATH "./src/modules/vision/models/cascades/haarcascade_frontalface_default.xml"

namespace Vision {

class Vision {
public:
    struct Config {
        bool drawFaceDetection = true;
    } config;

    Vision();
    ~Vision() = default;

    [[nodiscard]]
    cv::Mat preprocess(
        cv::Mat& frame
    );
    
   [[nodiscard]]
    std::vector<cv::Rect> detectFaces(
        const cv::Mat& frame
    );
    
    [[nodiscard]]
    std::vector<float> extractFeatures(
        cv::Mat& frame
    );

    [[nodiscard]]
    bool isValid(
        const cv::Mat& frame
    ) const noexcept;

private:
    cv::CascadeClassifier faceCascade_;

    void drawFaceDetection(
        cv::Mat& frame
    );

    [[nodiscard]]
    std::vector<cv::Rect> detectFacesGray(
        const cv::Mat& gray
    );

   
};

}