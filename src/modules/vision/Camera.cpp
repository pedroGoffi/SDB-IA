#include "modules/vision/Camera.hpp"

#include <stdexcept>
#include <string>

namespace Vision {

Camera::Camera(int device)
    : device_(device),
      camera_()
{
}

Camera::~Camera()
{
    this->close();
}

void Camera::open()
{
    if (this->isOpened()) {
        return;
    }

    if (!this->camera_.open(
            "/dev/video10",
            cv::CAP_V4L2
        )) {

        throw std::runtime_error(
            "Failed to open camera: " +
            std::to_string(this->device_)
        );
    }
}

void Camera::close()
{
    if (this->camera_.isOpened()) {
        this->camera_.release();
    }
}

bool Camera::isOpened() const noexcept
{
    return this->camera_.isOpened();
}

cv::Mat Camera::capture()
{
    if (!this->isOpened()) {
        throw std::runtime_error(
            "Camera is not opened"
        );
    }

    cv::Mat frame;

    if (!this->camera_.read(frame)) {
        throw std::runtime_error(
            "Failed to capture camera frame"
        );
    }

    if (frame.empty()) {
        throw std::runtime_error(
            "Captured camera frame is empty"
        );
    }

    return frame;
}

void Camera::setResolution(
    int width,
    int height
)
{
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument(
            "Camera resolution must be greater than zero"
        );
    }

    this->camera_.set(
        cv::CAP_PROP_FRAME_WIDTH,
        width
    );

    this->camera_.set(
        cv::CAP_PROP_FRAME_HEIGHT,
        height
    );
}

}