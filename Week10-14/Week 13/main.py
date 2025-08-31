import cv2
import os
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import models
from PIL import Image
from ultralytics import YOLO
from deepface import DeepFace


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

def change_brightness(image, factor=1.2):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = np.array(hsv, dtype=np.float64)
    hsv[:, :, 2] = hsv[:, :, 2] * factor
    hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
    hsv = np.array(hsv, dtype=np.uint8)
    bright_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bright_img

def add_noise(image, mean=0, std=10):
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    return noisy_image


class CustomFaceRecNN(nn.Module):
    def __init__(self, num_classes=2):
        super(CustomFaceRecNN, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        
        x = self.fc(x)
        return x

def load_lfw_dataset(min_faces=70, resize=0.4):
    lfw_people = fetch_lfw_people(min_faces_per_person=min_faces, resize=resize, color=False)
    X = lfw_people.images
    y = lfw_people.target
    target_names = lfw_people.target_names

    X = X.astype(np.float32) / 255.0
    X = X[:, np.newaxis, :, :]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_ds = TensorDataset(X_train, y_train)
    test_ds = TensorDataset(X_test, y_test)

    return train_ds, test_ds, len(target_names)

class CustomFaceRecNN(nn.Module):
    def __init__(self, num_classes):
        super(CustomFaceRecNN, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 7 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def train_model(model, train_ds, epochs=10, batch_size=32, lr=0.001):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")


def test_model(model, test_ds):
    test_loader = DataLoader(test_ds, batch_size=32)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch)
            pred_labels = preds.argmax(dim=1)
            correct += (pred_labels == y_batch).sum().item()
            total += y_batch.size(0)
    print(f"Test Accuracy: {correct / total * 100:.2f}%")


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

def face_recognition_stream(video_source=0, model_name="ResNet"):
    """
    Face detection and recognition in real-time using DeepFace and specified model.
    model_name: 'ResNet', 'VGG-Face', 'Facenet', 'OpenFace', 'DeepFace', 'Dlib', 'ArcFace'
    """
    cap = cv2.VideoCapture(video_source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        try:
            results = DeepFace.find(img_path=frame, db_path="faces_db", model_name=model_name, enforce_detection=False)
            for result in results[0].iterrows():
                row = result[1]
                x, y, w, h = row['source_x'], row['source_y'], row['source_w'], row['source_h']
                identity = row['identity'].split("/")[-1]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, identity, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        except Exception as e:
            print(f"Warning: {e}")

        cv2.imshow("Face Recognition Stream", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


import cv2
from deepface import DeepFace
import tempfile
import os

def extract_reference_face(frame):
    # Зберігаємо тимчасове зображення
    temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(temp_file.name, frame)
    try:
        # Використовуємо DeepFace для знаходження обличчя
        face_objs = DeepFace.extract_faces(img_path=temp_file.name, enforce_detection=True)
        if face_objs:
            face_img = face_objs[0]["face"]
            return face_img
    except Exception as e:
        print(f"Face extraction failed: {e}")
    finally:
        os.unlink(temp_file.name)
    return None

def recognize_faces_in_video(video_path, model_name="MobileNet"):
    cap = cv2.VideoCapture(video_path)
    reference_embedding = None
    reference_face_img = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if reference_embedding is None:
            reference_face_img = extract_reference_face(frame)
            if reference_face_img is not None:
                try:
                    reference_embedding = DeepFace.represent(reference_face_img, model_name=model_name)[0]["embedding"]
                    print("[INFO] Reference face embedding created.")
                except Exception as e:
                    print(f"Embedding error: {e}")
                    break
            else:
                print("[WARNING] No face found in the first frame.")
                break
            continue

        try:
            detections = DeepFace.extract_faces(frame, enforce_detection=False)
            for det in detections:
                face_img = det["face"]
                region = det["facial_area"]
                face_embedding = DeepFace.represent(face_img, model_name=model_name)[0]["embedding"]

                # Обчислюємо косинусну схожість
                distance = DeepFace.cosine(reference_embedding, face_embedding)
                identity = "Match" if distance < 0.3 else "Unknown"

                x, y, w, h = region["x"], region["y"], region["w"], region["h"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0) if identity == "Match" else (0, 0, 255), 2)
                cv2.putText(frame, identity, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if identity == "Match" else (0, 0, 255), 2)

        except Exception as e:
            print(f"Recognition error: {e}")

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

def get_first_face_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    face_img = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No face found in the video.")
            break
        face_img = extract_reference_face(frame)
        if face_img is not None:
            print("[INFO] Found a reference face.")
            break

    cap.release()
    return face_img


if __name__ == "__main__":
    reference_face_img = extract_reference_face(frame)
    recognize_faces_in_video("videos/people_walking_short1.mp4", model_name="ResNet")
