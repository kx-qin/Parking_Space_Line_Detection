import cv2
import numpy as np


ellipse_width_ratio = 1.0
ellipse_top_height_ratio = 1
ellipse_bottom_height_ratio = 0.6


def precompute_asymmetric_ellipse_mask(H, W):

    center_x, center_y = W // 2, H // 2
    max_distance = H // 2


    full_mask = np.ones((H, W), dtype=np.uint8) * 255


    top_distance = int(max_distance * ellipse_top_height_ratio)
    bottom_distance = int(max_distance * ellipse_bottom_height_ratio)


    top_axes = (int(W * ellipse_width_ratio / 2), top_distance)
    cv2.ellipse(full_mask, (center_x, center_y), top_axes, 0, 0, 180, 0, -1)


    bottom_axes = (int(W * ellipse_width_ratio / 2), bottom_distance)
    cv2.ellipse(full_mask, (center_x, center_y), bottom_axes, 0, 180, 360, 0, -1)

    return full_mask


def resize_image_to_fit_display(img, max_display_width=1200, max_display_height=800):

    h, w = img.shape[:2]


    if w <= max_display_width and h <= max_display_height:
        return img, 1.0


    scale_x = max_display_width / w
    scale_y = max_display_height / h
    scale = min(scale_x, scale_y)


    new_width = int(w * scale)
    new_height = int(h * scale)


    resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)

    return resized_img, scale


def interactive_visualization():

    global ellipse_width_ratio, ellipse_top_height_ratio, ellipse_bottom_height_ratio


    image_path = input("Please enter the image path: ").strip().strip('"')

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Unable to read image {image_path}")
        return

    H, W = img.shape[:2]
    print(f"size {W}x{H}")


    window_name = 'Ellipse Visualization (Press q to quit, r to reset)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)


    max_display_width = 1200
    max_display_height = 800

    if W > max_display_width or H > max_display_height:
        scale_x = max_display_width / W
        scale_y = max_display_height / H
        scale = min(scale_x, scale_y)
        initial_width = int(W * scale)
        initial_height = int(H * scale)
        cv2.resizeWindow(window_name, initial_width, initial_height)

    else:
        cv2.resizeWindow(window_name, W, H)


    cv2.createTrackbar('Width Ratio', window_name, int(ellipse_width_ratio * 100), 200, lambda x: None)
    cv2.createTrackbar('Bottom Height', window_name, int(ellipse_top_height_ratio * 100), 100, lambda x: None)
    cv2.createTrackbar('Top Height', window_name, int(ellipse_bottom_height_ratio * 100), 100,
                       lambda x: None)


    cv2.setTrackbarPos('Width Ratio', window_name, int(ellipse_width_ratio * 100))
    cv2.setTrackbarPos('Bottom Height', window_name, int(ellipse_top_height_ratio * 100))
    cv2.setTrackbarPos('Top Height', window_name, int(ellipse_bottom_height_ratio * 100))

    print("Use the sliders to adjust the ellipse parameters, press 'q' to quit, press 'r' to reset")

    while True:

        ellipse_width_ratio = cv2.getTrackbarPos('Width Ratio', window_name) / 100.0
        ellipse_top_height_ratio = cv2.getTrackbarPos('Bottom Height', window_name) / 100.0
        ellipse_bottom_height_ratio = cv2.getTrackbarPos('Top Height', window_name) / 100.0

        H, W = img.shape[:2]
        ellipse_mask = precompute_asymmetric_ellipse_mask(H, W)


        vis_img = img.copy()


        alpha = 0.3
        overlay = vis_img.copy()
        ellipse_inner = 255 - ellipse_mask
        overlay[ellipse_inner > 0] = [0, 0, 255]

        cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0, vis_img)


        center_x, center_y = W // 2, H // 2
        max_distance = H // 2

        top_distance = int(max_distance * ellipse_top_height_ratio)
        bottom_distance = int(max_distance * ellipse_bottom_height_ratio)

        top_axes = (int(W * ellipse_width_ratio / 2), top_distance)
        cv2.ellipse(vis_img, (center_x, center_y), top_axes, 0, 0, 180, (0, 0, 255), 2)

        bottom_axes = (int(W * ellipse_width_ratio / 2), bottom_distance)
        cv2.ellipse(vis_img, (center_x, center_y), bottom_axes, 0, 180, 360, (0, 0, 255), 2)


        cv2.line(vis_img, (center_x, 0), (center_x, H), (0, 255, 0), 1)
        cv2.line(vis_img, (0, center_y), (W, center_y), (0, 255, 0), 1)

        param_text = f"Width: {ellipse_width_ratio:.2f}, Top: {ellipse_top_height_ratio:.2f}, Bottom: {ellipse_bottom_height_ratio:.2f}"
        cv2.putText(vis_img, param_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis_img, param_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)


        display_img, scale = resize_image_to_fit_display(vis_img)

        cv2.imshow(window_name, display_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):

            ellipse_width_ratio = 1.0
            ellipse_top_height_ratio = 0.3
            ellipse_bottom_height_ratio = 0.6
            cv2.setTrackbarPos('Width Ratio', window_name, 100)
            cv2.setTrackbarPos('Top Height', window_name, 30)
            cv2.setTrackbarPos('Bottom Height', window_name, 60)

    cv2.destroyAllWindows()


    print("\n" + "=" * 50)
    print("Final ellipse parameters:")
    print(f"ellipse_width_ratio (ellipse_width_ratio): {ellipse_width_ratio:.3f}")
    print(f"top_ratio (ellipse_top_height_ratio): {ellipse_top_height_ratio:.3f}")
    print(f"bottom_ratio (ellipse_bottom_height_ratio): {ellipse_bottom_height_ratio:.3f}")
    print("=" * 50)

    # 返回参数值，方便其他程序使用
    return ellipse_width_ratio, ellipse_top_height_ratio, ellipse_bottom_height_ratio


if __name__ == "__main__":
    final_params = interactive_visualization()
    print("\n您可以在代码中使用以下参数:")
    print(f"ellipse_width_ratio = {final_params[0]:.3f}")
    print(f"bottom_ratio = {final_params[1]:.3f}")
    print(f"top_ratio = {final_params[2]:.3f}")