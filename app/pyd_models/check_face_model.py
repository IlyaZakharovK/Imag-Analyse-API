from pydantic import BaseModel

class CheckFaceModel(BaseModel):
    on_photo: bool
    persons_count: int
