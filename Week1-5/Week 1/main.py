import cv2
import os

def load_and_display_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: The file '{image_path}' does not exist.")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load the image from '{image_path}'.")
        return
    
    cv2.imshow("Face Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    image_path = "images/face1.jpg"
    load_and_display_image(image_path)