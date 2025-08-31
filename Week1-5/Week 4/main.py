import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    image_path = "Week 3/images/face1.jpg"
    image = cv2.imread(image_path)
    if image is not None:
        load_and_display_image(image_path)

        thresholded_image = threshold_segmentation(image)
        otsu_image = otsu_threshold(image)
        
        cv2.imshow("Threshold Segmentation", thresholded_image)
        cv2.waitKey(0)
        
        cv2.imshow("Otsu's Thresholding", otsu_image)
        cv2.waitKey(0)
        
        
        watershed_image = watershed_segmentation(image.copy())
        grabcut_image = grabcut_segmentation(image.copy())
        
        cv2.imshow("Watershed Segmentation", watershed_image)
        cv2.waitKey(0)
        
        cv2.imshow("GrabCut Segmentation", grabcut_image)
        cv2.waitKey(0)
        
        cv2.destroyAllWindows()