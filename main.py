from stereo.calibration.checkerboard import board_object_points, detect_board
from stereo.config import BOARD_INNER, CALIB_DIR, LEFT_IMAGE, RIGHT_IMAGE, SQUARE_SIZE_MM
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

    # 5. Generate 3D object points
    object_points = board_object_points(BOARD_INNER, SQUARE_SIZE_MM)

    # 6. Initialize calibration data
    all_object_points = []
    all_image_points = []

    image_size = None

    # 7. Detect checkerboard corners
    for path in calibration_files:
        image, metadata = read_rgb(path)

        H, W = image.shape[:2]

        if image_size is None:
            image_size = (W, H)

        elif image_size != (W, H):
            raise ValueError(f"Inconsistent image size: {path.name}")

        try:
            corners = detect_board(image, BOARD_INNER)

        except ValueError:
            print(f"[FAILED] {path.name}")
            continue

        if corners is None:
            print(f"[FAILED] {path.name}")
            continue

        # 8. Store corresponding points
        all_object_points.append(object_points.copy())

        all_image_points.append(corners.reshape(-1, 1, 2))

        print(f"[OK] {path.name}: {len(corners)} corners, {W} x {H}")

    if not all_image_points:
        raise RuntimeError("No checkerboard corners detected.")

    # 9. Output calibration information
    print("\nCalibration data")
    print("------------------")

    print("Image size", image_size)
    print("Successful images:", len(all_image_points))
    print("Object points:", all_object_points[0].shape)
    print("Image points:", all_image_points[0].shape)


if __name__ == "__main__":
    main()
