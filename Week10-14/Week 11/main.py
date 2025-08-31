import cv2
import os
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from ultralytics import YOLO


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


def preprocess_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    erosion = cv2.erode(mask, kernel, iterations=1)
    dilation = cv2.dilate(mask, kernel, iterations=1)
    opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return erosion, dilation, opening, closing


def scale_image(image, scale_factor=1.2):
    height, width = image.shape[:2]
    scaled_image = cv2.resize(image, (int(width * scale_factor), int(height * scale_factor)))
    return scaled_image

def rotate_image(image, angle=15):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
    return rotated_image

def perspective_transform(image, src=[120, 20], dst=[20, -20]):
    height, width = image.shape[:2]
    
    src_points = np.float32([src, [width, src[1]], [src[0], height-src[1]], [width-src[0], height-src[1]]])
    
    dst_points = np.float32([dst, [width, dst[1]], [dst[0], height], [width, height]])
    
    matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    transformed_image = cv2.warpPerspective(image, matrix, (width, height))
    return transformed_image

def demo_face_corrections(image_path):
    image = cv2.imread(image_path)
    
    scaled = scale_image(image, scale_factor=1.3)
    rotated = rotate_image(image, angle=25)
    transformed = perspective_transform(image)

    cv2.imshow("Original", image)
    cv2.imshow("Scaled", scaled)
    cv2.imshow("Rotated", rotated)
    cv2.imshow("Perspective Transformed", transformed)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def transform_and_segment_face(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Cannot load image")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face = image[y:y+h, x:x+w]

        scaled = cv2.resize(face, None, fx=1.2, fy=1.2, interpolation=cv2.INTER_LINEAR)

        rows, cols = face.shape[:2]
        M_rot = cv2.getRotationMatrix2D((cols/2, rows/2), 15, 1)
        rotated = cv2.warpAffine(face, M_rot, (cols, rows))

        pts1 = np.float32([[0,0], [cols-1,0], [0,rows-1], [cols-1,rows-1]])
        pts2 = np.float32([[10,10], [cols-10,20], [20,rows-10], [cols-20,rows-20]])
        M_persp = cv2.getPerspectiveTransform(pts1, pts2)
        transformed = cv2.warpPerspective(face, M_persp, (cols, rows))

        gray_face = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_face, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        erosion, dilation, opening, closing = preprocess_mask(mask)

        cv2.imshow("Original Face", face)
        cv2.imshow("Scaled", scaled)
        cv2.imshow("Rotated", rotated)
        cv2.imshow("Perspective Transform", transformed)
        cv2.imshow("Otsu Mask", mask)
        cv2.imshow("Erosion", erosion)
        cv2.imshow("Dilation", dilation)
        cv2.imshow("Opening", opening)
        cv2.imshow("Closing", closing)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def load_images_from_folder(folder):
    images = []
    labels = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            label = filename.split("_")[0]  # assumes filenames like person1_img1.jpg
            images.append(img)
            labels.append(label)
    return images, labels

def extract_hog_features(images, resize_dim=(128, 128)):
    feature_vectors = []
    for img in images:
        resized = cv2.resize(img, resize_dim)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        fd = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=False)
        feature_vectors.append(fd)
    return np.array(feature_vectors)

def classify_faces(feature_vectors, labels):
    if len(feature_vectors) == 0 or len(labels) == 0:
        print("Error: No features or labels available for classification.")
        return

    le = LabelEncoder()
    y = le.fit_transform(labels)

    all_labels = le.transform(le.classes_)

    print("\nSVM Results:")
    svm = SVC()
    svm.fit(feature_vectors, y)
    y_pred = svm.predict(feature_vectors)
    print(classification_report(y, y_pred, labels=all_labels, target_names=le.classes_))

    print("\nRandom Forest Results:")
    rf = RandomForestClassifier()
    rf.fit(feature_vectors, y)
    y_pred = rf.predict(feature_vectors)
    print(classification_report(y, y_pred, labels=all_labels, target_names=le.classes_))

    print("\nKNN Results:")
    knn = KNeighborsClassifier()
    knn.fit(feature_vectors, y)
    y_pred = knn.predict(feature_vectors)
    print(classification_report(y, y_pred, labels=all_labels, target_names=le.classes_))



def detect_faces_resnet(image):
    """
    Detect faces using ResNet-18 pretrained model and sliding window.
    Note: This is a classification-based approach, not a true object detector.
    """
    resnet = models.resnet18(pretrained=True)
    resnet.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(image, scaleFactor=1.1, minNeighbors=5)

    image_copy = image.copy()
    for (x, y, w, h) in faces:
        face_img = image[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        input_tensor = transform(face_pil).unsqueeze(0)

        with torch.no_grad():
            outputs = resnet(input_tensor)
            _, predicted = torch.max(outputs, 1)
        
        label = predicted.item()
        cv2.rectangle(image_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image_copy, f"ResNet class: {label}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return image_copy


def detect_faces_mobilenet(image):
    """
    Detect faces using MobileNet V2 pretrained model.
    """
    mobilenet = models.mobilenet_v2(pretrained=True)
    mobilenet.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(image, scaleFactor=1.1, minNeighbors=5)

    image_copy = image.copy()
    for (x, y, w, h) in faces:
        face_img = image[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        input_tensor = transform(face_pil).unsqueeze(0)

        with torch.no_grad():
            outputs = mobilenet(input_tensor)
            _, predicted = torch.max(outputs, 1)
        
        label = predicted.item()
        cv2.rectangle(image_copy, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(image_copy, f"MobileNet class: {label}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    return image_copy

def detect_faces_yolo(image_path):
    model = YOLO('yolov8n.pt')  # or yolov5s.pt

    results = model(image_path)
    result_image = results[0].plot()

    cv2.imshow("YOLO Face Detection", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results[0]


if __name__ == "__main__":
    image_path = "./images/people2.jpg"
    image = cv2.imread(image_path)

    if image is not None:
        resnet_output = detect_faces_resnet(image)
        mobilenet_output = detect_faces_mobilenet(image)

        cv2.imshow("ResNet Detection", resnet_output)
        cv2.imshow("MobileNet Detection", mobilenet_output)
        detect_faces_yolo(image_path)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if False and __name__ == "__main__":
    dataset_path = "faces_dataset"
    images, labels = load_images_from_folder(dataset_path)
    print(f"Loaded {len(images)} images from {dataset_path}")

    if len(images) == 0:
        print("No images found. Please check your dataset path and structure.")
    else:
        features = extract_hog_features(images)
        print(f"Extracted HOG features for {len(features)} images.")
        classify_faces(features, labels)