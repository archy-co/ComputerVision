import cv2
import numpy as np

def analyze_optical_flow(video_source=0):
    """
    0 is webcam, otherwise string -- path to video
    """
    cap = cv2.VideoCapture(video_source)
    ret, frame1 = cap.read()

    if not ret:
        print("Couldn't open video")
        return

    prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

    hsv = np.zeros_like(frame1)
    hsv[..., 1] = 255

    while True:
        ret, frame2 = cap.read()
        if not ret:
            break
        next = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(prvs, next, None, 
                                            pyr_scale=0.5, levels=3, winsize=15, 
                                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

        bgr_flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        cv2.imshow('Optical Flow (Farneback)', bgr_flow)

        # q to exit
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

        prvs = next

    cap.release()
    cv2.destroyAllWindows()


def background_subtraction_mask_only(video_source=0):
    cap = cv2.VideoCapture(video_source)
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = back_sub.apply(frame)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('Original Frame with Detections', frame)
        cv2.imshow('Foreground Mask', fg_mask)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def background_subtraction_foreground_color(video_source=0):
    cap = cv2.VideoCapture(video_source)
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = back_sub.apply(frame)

        # 3 by 3 seems to work the best, at least for the given video
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask_cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)

        _, fg_mask_binary = cv2.threshold(fg_mask_cleaned, 200, 255, cv2.THRESH_BINARY)

        foreground = cv2.bitwise_and(frame, frame, mask=fg_mask_binary)

        cv2.imshow('Original Frame', frame)
        cv2.imshow('Foreground Mask (Binary)', fg_mask_binary)
        cv2.imshow('Foreground in Color', foreground)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # analyze_optical_flow("videos/people_walking_short1.mp4")
    background_subtraction_mask_only("videos/people_walking_short1.mp4")
    background_subtraction_foreground_color("videos/people_walking_short1.mp4")
