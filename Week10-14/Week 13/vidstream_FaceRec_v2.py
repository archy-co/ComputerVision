import cv2
import torch
from torchvision import models, transforms
from PIL import Image

def detect_faces_resnet(image):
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

def recognize_faces_in_video(video_path, model_name="MobileNet"):
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if model_name == 'MobileNet':
            frame_with_faces = detect_faces_mobilenet(frame)
            
        elif model_name == 'ResNet':
            frame_with_faces = detect_faces_resnet(frame)
        
        else: 
            print(f"Error. Unknown model{model_name}.")
            break

        cv2.imshow("Face Recognition", frame_with_faces)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces_in_video("videos/people_walking_short1.mp4", model_name="ResNet")  # or "ResNet"