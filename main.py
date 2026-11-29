from stereo.config import CALIB_DIR, LEFT_IMAGE, RIGHT_IMAGE
from stereo.image_io import find_calibration_images, read_rgb
from stereo.image_processing import rgb_to_gray


def main():

    # 1. Calibration image paths
    calibration_files = find_calibration_images(CALIB_DIR)

    # 2. Read stereo images
    left_rgb, left_meta = read_rgb(LEFT_IMAGE)
    right_rgb, right_meta = read_rgb(RIGHT_IMAGE)

    # 3. Convert RGB images to grayscale
    left_gray = rgb_to_gray(left_rgb)
    right_gray = rgb_to_gray(right_rgb)

    # 4. Output image information
    print("Calibration images:", len(calibration_files))

    print("Left RGB:", left_rgb.shape)
    print("Right RGB:", right_rgb.shape)

    print("Left Grayscale:", left_gray.shape)
    print("Right Grayscale:", right_gray.shape)

    print("Left metadata:", left_meta)
    print("Right metadata:", right_meta)


if __name__ == "__main__":
    main()
