import torch

from app.ai_functions.model_config import freckles_model_ft


async def freckles_predict(image):
    with torch.no_grad():
        outputs = freckles_model_ft(image)
        _, preds = torch.max(outputs, 1)
    class_names = [False, True]
    return class_names[preds.item()]