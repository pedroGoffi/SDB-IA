#include "modules/vision/Vision.hpp"


#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>

namespace Vision {
Vision::Vision(){
    if(this->config.drawFaceDetection && !this->faceCascade_.load(FACE_CASCADE_PATH)){
        throw std::runtime_error(
            "Failed to load face detector: " FACE_CASCADE_PATH
        );
    }
}
bool Vision::isValid(
    const cv::Mat& frame
) const noexcept
{
    return !frame.empty() &&
           frame.rows > 0 &&
           frame.cols > 0;
}

cv::Mat Vision::preprocess(
    cv::Mat& frame
)
{
    if (!this->isValid(frame)) {
        throw std::invalid_argument(
            "Invalid vision frame"
        );
    }

    if(this->config.drawFaceDetection){
        this->drawFaceDetection(
            frame
        );
    }

    cv::Mat processed;

    cv::cvtColor(
        frame,
        processed,
        cv::COLOR_BGR2RGB
    );
    

    return processed;
}

std::vector<float> Vision::extractFeatures(
    cv::Mat& frame
) 
{
    if (!this->isValid(frame)) {
        throw std::invalid_argument(
            "Invalid vision frame"
        );
    }

    cv::Mat processed =
        this->preprocess(frame);

    cv::Mat normalized;

    processed.convertTo(
        normalized,
        CV_32F,
        1.0 / 255.0
    );

    std::vector<float> features;

    features.reserve(
        normalized.total() *
        normalized.channels()
    );

    if (normalized.isContinuous()) {

        const float* data =
            normalized.ptr<float>();

        const std::size_t count =
            normalized.total() *
            normalized.channels();

        features.assign(
            data,
            data + count
        );

        return features;
    }

    for (int row = 0;
         row < normalized.rows;
         ++row) {

        const float* data =
            normalized.ptr<float>(row);

        const std::size_t count =
            static_cast<std::size_t>(
                normalized.cols *
                normalized.channels()
            );

        features.insert(
            features.end(),
            data,
            data + count
        );
    }

    return features;
}


std::vector<cv::Rect> Vision::detectFacesGray(
    const cv::Mat& gray
) 
{
    std::vector<cv::Rect> faces;

    if (gray.empty()) {
        return faces;
    }
    
    this->faceCascade_.detectMultiScale(
        gray,
        faces,

        // scaleFactor
        1.1,

        // minNeighbors
        5,

        // flags
        0,

        // minimum face size
        cv::Size(60, 60)
    );

    return faces;
}


std::vector<cv::Rect> Vision::detectFaces(
    const cv::Mat& frame
)
{
    if (frame.empty()) {
        return {};
    }

    cv::Mat gray;

    if (frame.channels() == 1) {

        gray = frame;
    }
    else {

        cv::cvtColor(
            frame,
            gray,
            cv::COLOR_BGR2GRAY
        );
    }

    cv::equalizeHist(
        gray,
        gray
    );

    return this->detectFacesGray(
        gray
    );
}


void Vision::drawFaceDetection(
    cv::Mat& frame
)
{
    if (frame.empty()) {
        return;
    }

    const std::vector<cv::Rect> faces =
        this->detectFaces(frame);

    for (
        std::size_t i = 0;
        i < faces.size();
        ++i
    ) {
        const cv::Rect& face =
            faces[i];

        // =========================================
        // FACE BOUNDING BOX
        // =========================================

        cv::rectangle(
            frame,
            face,
            cv::Scalar(0, 255, 0),
            2,
            cv::LINE_AA
        );

        // =========================================
        // FACE CENTER
        // =========================================

        const cv::Point center(
            face.x + face.width / 2,
            face.y + face.height / 2
        );

        cv::circle(
            frame,
            center,
            4,
            cv::Scalar(0, 0, 255),
            -1,
            cv::LINE_AA
        );

        // =========================================
        // CROSSHAIR
        // =========================================

        cv::line(
            frame,
            cv::Point(
                center.x - 15,
                center.y
            ),
            cv::Point(
                center.x + 15,
                center.y
            ),
            cv::Scalar(255, 0, 0),
            1,
            cv::LINE_AA
        );

        cv::line(
            frame,
            cv::Point(
                center.x,
                center.y - 15
            ),
            cv::Point(
                center.x,
                center.y + 15
            ),
            cv::Scalar(255, 0, 0),
            1,
            cv::LINE_AA
        );

        // =========================================
        // FACE MIDLINES
        // =========================================

        cv::line(
            frame,
            cv::Point(
                face.x,
                center.y
            ),
            cv::Point(
                face.x + face.width,
                center.y
            ),
            cv::Scalar(255, 0, 0),
            1,
            cv::LINE_AA
        );

        cv::line(
            frame,
            cv::Point(
                center.x,
                face.y
            ),
            cv::Point(
                center.x,
                face.y + face.height
            ),
            cv::Scalar(255, 0, 0),
            1,
            cv::LINE_AA
        );

        // =========================================
        // CORNER MARKERS
        // =========================================

        constexpr int cornerLength = 15;

        // Top-left
        cv::line(
            frame,
            cv::Point(face.x, face.y),
            cv::Point(
                face.x + cornerLength,
                face.y
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        cv::line(
            frame,
            cv::Point(face.x, face.y),
            cv::Point(
                face.x,
                face.y + cornerLength
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        // Top-right
        cv::line(
            frame,
            cv::Point(
                face.x + face.width,
                face.y
            ),
            cv::Point(
                face.x + face.width -
                    cornerLength,
                face.y
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        cv::line(
            frame,
            cv::Point(
                face.x + face.width,
                face.y
            ),
            cv::Point(
                face.x + face.width,
                face.y + cornerLength
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        // Bottom-left
        cv::line(
            frame,
            cv::Point(
                face.x,
                face.y + face.height
            ),
            cv::Point(
                face.x + cornerLength,
                face.y + face.height
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        cv::line(
            frame,
            cv::Point(
                face.x,
                face.y + face.height
            ),
            cv::Point(
                face.x,
                face.y + face.height -
                    cornerLength
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        // Bottom-right
        cv::line(
            frame,
            cv::Point(
                face.x + face.width,
                face.y + face.height
            ),
            cv::Point(
                face.x + face.width -
                    cornerLength,
                face.y + face.height
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        cv::line(
            frame,
            cv::Point(
                face.x + face.width,
                face.y + face.height
            ),
            cv::Point(
                face.x + face.width,
                face.y + face.height -
                    cornerLength
            ),
            cv::Scalar(0, 255, 0),
            3
        );

        // =========================================
        // FACE ID
        // =========================================

        const std::string label =
            "FACE " +
            std::to_string(i + 1);

        const cv::Point labelPosition(
            face.x,
            std::max(
                face.y - 10,
                20
            )
        );

        cv::putText(
            frame,
            label,
            labelPosition,
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 255, 0),
            2,
            cv::LINE_AA
        );
    }

    // =============================================
    // GLOBAL FACE COUNTER
    // =============================================

    const std::string status =
        "Faces detected: " +
        std::to_string(faces.size());

    cv::putText(
        frame,
        status,
        cv::Point(20, 35),
        cv::FONT_HERSHEY_SIMPLEX,
        0.7,
        cv::Scalar(0, 255, 0),
        2,
        cv::LINE_AA
    );
}

}