import asyncio

from PIL import Image

from app.ai_functions.model_config import predict_face, model_face, class_names_face


async def face_class_prediction(image: Image):
    predicted_label, _ = predict_face(image, model_face, class_names_face)
    return predicted_label


if __name__ == "__main__":
    image_path = r"C:\Users\User\PycharmProjects\Neyro40k\imgs\i2.jpg"
    asyncio.run(face_class_prediction(Image.open(image_path)))