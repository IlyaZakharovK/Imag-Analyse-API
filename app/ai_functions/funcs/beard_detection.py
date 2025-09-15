import asyncio

import cv2
import numpy as np
from PIL import Image

from app.ai_functions.model_config import face_cascade


async def detect_beard(image: Image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    if img is None:
        print("Ошибка загрузки изображения")
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        print("Лицо не обнаружено")
        return False

    x, y, w, h = faces[0]

    mask = np.zeros_like(img)
    mask = cv2.ellipse(
        mask,
        (int((x + w) / 1.2), y + h),
        (69, 69),
        0, 0, -180,
        (255, 255, 255),
        thickness=-1
    )

    result = np.bitwise_and(img, mask)

    hsv_img = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)

    low_black = np.array([94, 80, 2])
    high_black = np.array([126, 255, 255])

    beard_mask = cv2.inRange(hsv_img, low_black, high_black)

    has_beard = cv2.countNonZero(beard_mask) > 0

    return has_beard


if __name__ == '__main__':
    asyncio.run(detect_beard(Image.open(r'C:\Users\User\PycharmProjects\Neyro40k\imgs\i2.jpg')))