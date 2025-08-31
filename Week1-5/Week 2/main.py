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

if __name__ == "__main__":
    image_path = "images/face3.bmp"
    image = cv2.imread(image_path)
    if image is not None:
        load_and_display_image(image_path)
        plot_histogram(image)
        enhanced_image = enhance_contrast(image)
        cv2.imshow("Enhanced Contrast Image", enhanced_image)
        cv2.waitKey(0)  # press any key
        cv2.destroyAllWindows()