import asyncio

import torch

from app.ai_functions.model_config import hair_model_ft


async def hair_predict(image):
    with torch.no_grad():
        outputs = hair_model_ft(image)
        _, preds = torch.max(outputs, 1)
    class_names = ["curly", "straight", "wawy"]
    return class_names[preds.item()]


if __name__ == '__main__':
    asyncio.run(hair_predict(Image.open(r'C:\Users\User\PycharmProjects\Neyro40k\imgs\i.jpg')))
