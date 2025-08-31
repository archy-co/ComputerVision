import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog

def load_and_display_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: The file '{image_path}' does not exist.")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load the image from '{image_path}'.")
        return
    
    # Image characteristics
    print(f"Image Shape: {image.shape}")
    print(f"Image Data Type: {image.dtype}")
    
    cv2.imshow("Face Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def plot_histogram(image):
    """
    Brightness histogram
    """
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    plt.hist(grayscale.ravel(), bins=256, range=[0,256], color='black', alpha=0.7)
    plt.title("Brightness Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()

def enhance_contrast(image):
    """
    Enhances contrast using CLAHE (preserves color)
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    
    lab_eq = cv2.merge((l_eq, a, b))
    enhanced_image = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    return enhanced_image

def apply_filters(image):
    """
    Applies Gaussian, median, and bilateral filters to reduce noise
    """
    gaussian_blur = cv2.GaussianBlur(image, (5, 5), 0)
    median_blur = cv2.medianBlur(image, 5)
    bilateral_filter = cv2.bilateralFilter(image, 9, 75, 75)
    return gaussian_blur, median_blur, bilateral_filter

def sharpen_image(image):
    """
    Sharpens the image using a kernel filter
    """
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(image, -1, kernel)
    return sharpened

def threshold_segmentation(image):
    """
    Simple threshold segmentation
    """
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(grayscale, 127, 255, cv2.THRESH_BINARY)
    return thresh

def otsu_threshold(image):
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh_otsu = cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh_otsu

def watershed_segmentation(image):
    """
    Watershed algorithm for foreground-background separation
    """
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    markers = cv2.connectedComponents(sure_fg)[1]
    markers += 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)
    image[markers == -1] = [0, 0, 255]
    return image

def grabcut_segmentation(image):
    """
    GrabCut algorithm for foreground-background separation
    """
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (50, 50, image.shape[1] - 100, image.shape[0] - 100)
    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    segmented = image * mask2[:, :, np.newaxis]
    return segmented

def detect_face_contours(image):
    """
    Detects and refines facial contours using Canny edge detection and morphological operations
    """
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Morphological operations to enhance edges
    kernel = np.ones((3, 3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)
    
    contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_with_contours = image.copy()
    cv2.drawContours(image_with_contours, contours, -1, (0, 255, 0), 2)
    
    return image_with_contours

def detect_features(image):
    """
    Detects facial features using SIFT, SURF, ORB, and HOG descriptors.
    """
    # We should convert to grayscale for feature detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create()
    keypoints_sift = sift.detect(gray, None)
    image_sift = cv2.drawKeypoints(image.copy(), keypoints_sift, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    
    # Note, that since SURF is patented, it is removed from OpenCV's main build
    try:
        surf = cv2.xfeatures2d.SURF_create(400)
        keypoints_surf = surf.detect(gray, None)
        image_surf = cv2.drawKeypoints(image.copy(), keypoints_surf, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    except:
        print("Warning: SURF algorithm is patented and is excluded in this configuration of cv;\nSet OPENCV_ENABLE_NONFREE CMake option.\nAlternatively, use older version of cv package")
        image_surf = image.copy()
    
    
    orb = cv2.ORB_create(nfeatures=1000)
    keypoints_orb = orb.detect(gray, None)
    image_orb = cv2.drawKeypoints(image.copy(), keypoints_orb, None, color=(0, 255, 0), flags=0)
    
    
    fd, hog_image = hog(gray, orientations=8, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), visualize=True, feature_vector=True)
    
    hog_image_normalized = (hog_image / hog_image.max() * 255).astype(np.uint8)
    image_hog = cv2.cvtColor(hog_image_normalized, cv2.COLOR_GRAY2BGR)
    
    return image_sift, image_surf, image_orb, image_hog


if __name__ == "__main__":
    image_path = "images/face3.bmp"
    image = cv2.imread(image_path)
    if image is not None:
        load_and_display_image(image_path)
        
        contours_image = detect_face_contours(image.copy())
        cv2.imshow("Face Contours", contours_image)
        cv2.waitKey(0)
        
        image_sift, image_surf, image_orb, image_hog = detect_features(image.copy())
        
        cv2.imshow("SIFT Keypoints", image_sift)
        cv2.waitKey(0)
        
        cv2.imshow("SURF Keypoints", image_surf)
        cv2.waitKey(0)
        
        cv2.imshow("ORB Keypoints", image_orb)
        cv2.waitKey(0)
        
        cv2.imshow("HOG Features", image_hog)
        cv2.waitKey(0)
        
        cv2.destroyAllWindows()