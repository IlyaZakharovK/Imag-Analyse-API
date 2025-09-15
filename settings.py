from pydantic.v1 import BaseSettings
from dotenv import load_dotenv
import os


load_dotenv()

class Settings(BaseSettings):

     API_PORT: int = os.getenv("API_PORT")
     DEVICE: str = os.getenv("DEVICE")

     class Config:
          env_file = ".env"


settings = Settings()
