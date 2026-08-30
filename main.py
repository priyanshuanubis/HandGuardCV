import cv2
import numpy as np
import time

# --- Configuration & Constants ---
CAMERA_INDEX = 0           # Change if using an external webcam
FRAME_WIDTH = 640          # Working frame width (smaller = faster processing)
FRAME_HEIGHT = 480         # Working frame height
BLUR_SIZE = (7, 7)
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# Virtual Boundary Dimensions (as fraction of frame dimensions)
RECT_W_FRAC = 0.30
RECT_H_FRAC = 0.25

# Distance Thresholds (as fraction of minimum frame dimension)
WARNING_DIST_FRAC = 0.18
DANGER_DIST_FRAC = 0.06

# Skin Color Range - HSV Color Space
HSV_LOWER = np.array([0, 30, 60], dtype=np.uint8)
HSV_UPPER = np.array([25, 255, 255], dtype=np.uint8)

# Skin Color Range - YCrCb Color Space
YCRCB_LOWER = np.array([0, 135, 85], dtype=np.uint8)
YCRCB_UPPER = np.array([255, 180, 135], dtype=np.uint8)

MIN_CONTOUR_AREA = 2000

# UI Display Colors (BGR)
SAFE_COLOR = (0, 200, 0)       # Green
WARNING_COLOR = (0, 215, 255)  # Yellow
DANGER_COLOR = (0, 0, 255)     # Red
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX


def skin_mask(frame_bgr):
    """
    Combine HSV and YCrCb skin color segmentation to produce a robust binary mask.
    Applies Gaussian blurring and morphological operations to eliminate noise.
    """
    frame_blur = cv2.GaussianBlur(frame_bgr, BLUR_SIZE, 0)
    hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2YCrCb)

    mask_hsv = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
    mask_ycrcb = cv2.inRange(ycrcb, YCRCB_LOWER, YCRCB_UPPER)

    # Intersection of HSV and YCrCb masks
    mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)

    # Morphological filtering
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=2)
    mask = cv2.dilate(mask, MORPH_KERNEL, iterations=1)

    return mask


def largest_contour(mask):
    """Return the largest contour by area from the binary mask, or None if under threshold."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None
    return largest


def contour_centroid(cnt):
    """Compute the spatial centroid (cx, cy) of a contour using image moments."""
    m = cv2.moments(cnt)
    if m["m00"] == 0:
        return None
    cx = int(m["m10"] / m["m00"])
    cy = int(m["m01"] / m["m00"])
    return (cx, cy)


def farthest_point_from_centroid(cnt, centroid):
    """Return the point in the contour farthest from the centroid (estimated fingertip)."""
    cx, cy = centroid
    pts = cnt.reshape(-1, 2)
    dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
    idx = np.argmax(dists)
    return tuple(pts[idx]), float(dists[idx])


def distance_point_to_rect(pt, rect_tlbr):
    """
    Calculate Euclidean distance from a point to a rectangular boundary.
    Returns 0.0 if the point lies inside the boundary.
    rect_tlbr = (x1, y1, x2, y2)
    """
    x, y = pt
    x1, y1, x2, y2 = rect_tlbr
    if x1 <= x <= x2 and y1 <= y <= y2:
        return 0.0
    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 - y, 0, y - y2)
    return (dx * dx + dy * dy) ** 0.5


def draw_overlay(frame, rect_tlbr, state, fingertip=None, fps=0.0):
    """Render status text, boundary rectangle, fingertip marker, and danger overlay on the frame."""
    x1, y1, x2, y2 = rect_tlbr

    if state == "SAFE":
        col = SAFE_COLOR
    elif state == "WARNING":
        col = WARNING_COLOR
    else:
        col = DANGER_COLOR

    # Draw boundary rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)

    # Draw state HUD text
    cv2.putText(frame, f"STATE: {state}", (10, 30), TEXT_FONT, 1.0, col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), TEXT_FONT, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    # Draw fingertip marker
    if fingertip is not None:
        cv2.circle(frame, fingertip, 10, (255, 0, 0), -1)
        cv2.putText(frame, "FINGERTIP", (fingertip[0] + 12, fingertip[1]), TEXT_FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Blinking warning overlay on DANGER state
    if state == "DANGER":
        t = int(time.time() * 2)  # Blink frequency
        if t % 2 == 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.putText(frame, "DANGER DANGER", (int(frame.shape[1] * 0.12), int(frame.shape[0] * 0.5)),
                        TEXT_FONT, 2.0, (255, 255, 255), 4, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open camera device.")
        return

    # Calculate virtual rectangle boundaries centered on screen
    w, h = FRAME_WIDTH, FRAME_HEIGHT
    rect_w, rect_h = int(w * RECT_W_FRAC), int(h * RECT_H_FRAC)
    rect_x1 = (w - rect_w) // 2
    rect_y1 = (h - rect_h) // 2
    rect_x2 = rect_x1 + rect_w
    rect_y2 = rect_y1 + rect_h
    rect = (rect_x1, rect_y1, rect_x2, rect_y2)

    min_dim = min(w, h)
    warning_thresh = WARNING_DIST_FRAC * min_dim
    danger_thresh = DANGER_DIST_FRAC * min_dim

    prev_time = time.time()
    smooth_fps = 0.0
    show_mask = False

    print("HandGuardCV Running...")
    print("Controls: Press 'q' to quit | Press 'c' to toggle binary mask view")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        mask = skin_mask(frame)

        cnt = largest_contour(mask)
        fingertip = None
        state = "SAFE"

        if cnt is not None:
            centroid = contour_centroid(cnt)
            if centroid is not None:
                fingertip, _ = farthest_point_from_centroid(cnt, centroid)
                dist_to_rect = distance_point_to_rect(fingertip, rect)

                if dist_to_rect <= 0.0 or dist_to_rect <= danger_thresh:
                    state = "DANGER"
                elif dist_to_rect <= warning_thresh:
                    state = "WARNING"
                else:
                    state = "SAFE"

                cv2.drawContours(frame, [cnt], -1, (120, 120, 120), 2)
                cv2.circle(frame, centroid, 4, (0, 255, 255), -1)

                hull = cv2.convexHull(cnt)
                cv2.drawContours(frame, [hull], -1, (120, 255, 120), 1)

                cv2.putText(frame, f"dist_to_rect: {dist_to_rect:.0f}px", (10, FRAME_HEIGHT - 20),
                            TEXT_FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 1.0 / dt
            smooth_fps = 0.9 * smooth_fps + 0.1 * fps if smooth_fps else fps

        draw_overlay(frame, rect, state, fingertip=fingertip, fps=smooth_fps)

        if show_mask:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            combo = np.hstack((frame, cv2.resize(mask_bgr, (FRAME_WIDTH, FRAME_HEIGHT))))
            cv2.imshow("HandGuardCV - Main Frame | Skin Mask", combo)
        else:
            cv2.imshow("HandGuardCV", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            show_mask = not show_mask

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
