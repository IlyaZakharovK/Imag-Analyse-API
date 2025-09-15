import asyncio

from PIL import Image
from uvicorn import run

from app.ai_functions.main import process_photo
from app.api import api
from settings import settings



def preload_models():
    """Функция для предзагрузки моделей"""
    print("Preloading models...")

    # Просто обращаемся к моделям, чтобы они загрузились
    res =  asyncio.run(process_photo(Image.open('giromas.jpg')))

    print(f"Successfully loaded {res} models")
    print("Models are ready to use!")

if __name__ == '__main__':
    preload_models()
    run(api, host='0.0.0.0', port=settings.API_PORT)
