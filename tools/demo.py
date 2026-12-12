import cv2
import os
import glob


def play_image_sequence(image_folder, fps=30):
    """
    Play image sequence

    Parameters:
    image_folder: path to image folder
    fps: frame rate (controls playback speed)
    """
    # Get all image files and sort by filename
    images = sorted(glob.glob(os.path.join(image_folder, "*.jpg")) +
                    glob.glob(os.path.join(image_folder, "*.png")) +
                    glob.glob(os.path.join(image_folder, "*.jpeg")))

    if not images:
        print("No image files found")
        return

    print(f"Found {len(images)} images")
    print("Press 'q' to quit")
    print("Press 'p' to pause/resume")
    print("Press '→' or 'd' for next frame")
    print("Press '←' or 'a' for previous frame")
    print("Press 'r' to restart")

    delay = int(1000 / fps)  # Calculate delay per frame
    current_frame = 0
    paused = False
    window_name = 'Image Sequence Player'

    # Create window
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while current_frame < len(images):
        if not paused:
            # Read and display current frame
            img = cv2.imread(images[current_frame])
            if img is None:
                print(f"Unable to read image: {images[current_frame]}")
                current_frame += 1
                continue

            # Add frame information on image (optional)
            cv2.putText(img, f'Frame: {current_frame + 1}/{len(images)}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Display using the same window
            cv2.imshow(window_name, img)
            current_frame += 1

        # Keyboard control
        key = cv2.waitKey(delay) & 0xFF

        if key == ord('q'):  # Quit
            break
        elif key == ord('p'):  # Pause/resume
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == 81 or key == ord('a'):  # Left arrow or 'a' - previous frame
            current_frame = max(0, current_frame - 2)
            paused = True
        elif key == 83 or key == ord('d'):  # Right arrow or 'd' - next frame
            paused = True
        elif key == ord('r'):  # Restart
            current_frame = 0
            paused = False

    cv2.destroyAllWindows()


# Usage example
image_folder = ""  # Replace with your image folder path
play_image_sequence(image_folder, fps=24)