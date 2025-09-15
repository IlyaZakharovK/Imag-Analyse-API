import torch
from PIL import Image

from app.ai_functions.model_config import preprocess_image, female_body_model_ft, male_body_model_ft, gender_model_ft


async def female_body_predict(image):
    with torch.no_grad():
        outputs = female_body_model_ft(image)
        _, preds = torch.max(outputs, 1)
    class_names = ['athletic', 'fat', 'normal', 'slim']
    return class_names[preds.item()]


async def male_body_predict(image):
    with torch.no_grad():
        outputs = male_body_model_ft(image)
        _, preds = torch.max(outputs, 1)
    class_names = ['athletic', 'fat', 'normal', 'slim']
    return class_names[preds.item()]


async def gender_predict(image):
    with torch.no_grad():
        outputs = gender_model_ft(image)
        _, preds = torch.max(outputs, 1)
    class_names = ["female", "male"]
    return class_names[preds.item()]

funcs = {
    'female': female_body_predict,
    'male': male_body_predict
}

async def get_body_type(image):
    return await funcs[await gender_predict(image)](image)