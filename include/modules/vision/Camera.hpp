#pragma once

#include <opencv2/opencv.hpp>

namespace Vision {

class Camera {
public:
    explicit Camera(int device = 0);

    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    Camera(Camera&&) = delete;
    Camera& operator=(Camera&&) = delete;

    void open();

    void close();

    [[nodiscard]]
    bool isOpened() const noexcept;

    [[nodiscard]]
    cv::Mat capture();

    void setResolution(
        int width,
        int height
    );

private:
    int device_;
    cv::VideoCapture camera_;
};

}