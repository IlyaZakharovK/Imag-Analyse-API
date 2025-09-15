import cv2
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO
import torch
import torchvision.transforms as T
from PIL import Image
import torch.nn.functional as F

from settings import settings


device = settings.DEVICE


device = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")

if "cuda" in str(device) and ":" not in device:
    torch.cuda.set_device(0)

def to_device(model):
    return model.to(device)

#-----------YOLO models-----------
face_model = to_device(YOLO('app/models/model.pt'))
pose_8_model = to_device(YOLO('app/models/yolov8n-pose.pt'))
face_cascade = cv2.CascadeClassifier('app/models/haarcascade_frontalface_default.xml')

#-----------hair model-----------
hair_model_ft = models.resnet34(pretrained=False)
hair_num_ftrs = hair_model_ft.fc.in_features
hair_model_ft.fc = nn.Linear(hair_num_ftrs, 3)
hair_model_ft.load_state_dict(torch.load('app/models/hair_resnet34.pt', map_location=device))
hair_model_ft = to_device(hair_model_ft.eval())

#-----------face shape model-----------
def load_model_face(model_path):
    model = torch.load(model_path, map_location=device)
    return to_device(model.eval())

def preprocess_image_face(image):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(device)

def get_probabilities_face(logits):
    probabilities = F.softmax(logits, dim=1)
    percentages = probabilities * 100
    return percentages

def predict_face(image: Image, model, class_names):
    image_tensor = preprocess_image_face(image).to(device)
    model.eval()
    with torch.inference_mode():
        outputs = model(image_tensor)
        percentages = get_probabilities_face(outputs)
        _, predicted_class = torch.max(outputs, 1)
    predicted_label = class_names[predicted_class.item()]
    return predicted_label, percentages

class_names_face = ['heart', 'oblong', 'oval', 'round', 'square']
model_face = load_model_face('app/models/model_85_nn_.pth')

#-----------freckles model-----------
freckles_model_ft = models.resnet18(pretrained=False)
freckles_num_ftrs = freckles_model_ft.fc.in_features
freckles_model_ft.fc = nn.Linear(freckles_num_ftrs, 2)
freckles_model_ft.load_state_dict(torch.load('app/models/freckles_resnet18.pt', map_location=device))
freckles_model_ft = to_device(freckles_model_ft.eval())

#-----------gender model-----------
gender_model_ft = models.resnet18(pretrained=False)
gender_num_ftrs = gender_model_ft.fc.in_features
gender_model_ft.fc = nn.Linear(gender_num_ftrs, 2)
gender_model_ft.load_state_dict(torch.load('app/models/gender_resnet18.pt', map_location=device))
gender_model_ft = to_device(gender_model_ft.eval())

#-----------male body model-----------
male_body_model_ft = models.resnet18(pretrained=False)
male_body_num_ftrs = male_body_model_ft.fc.in_features
male_body_model_ft.fc = nn.Linear(male_body_num_ftrs, 4)
male_body_model_ft.load_state_dict(torch.load('app/models/male_body_resnet18.pt', map_location=device))
male_body_model_ft = to_device(male_body_model_ft.eval())

#-----------female body model-----------
female_body_model_ft = models.resnet18(pretrained=False)
female_body_num_ftrs = female_body_model_ft.fc.in_features
female_body_model_ft.fc = nn.Linear(female_body_num_ftrs, 4)
female_body_model_ft.load_state_dict(torch.load('app/models/female_body_resnet18.pt', map_location=device))
female_body_model_ft = to_device(female_body_model_ft.eval())

#-----------image preprocessing function-----------
def preprocess_image(image: Image):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = image.convert('RGB')
    return transform(image).unsqueeze(0).to(device)


if __name__ == "__main__":
    # Этот код выполнится только при прямом запуске файла
    print("All models loaded successfully!")
else:
    # Этот код выполнится при импорте модуля
    pass