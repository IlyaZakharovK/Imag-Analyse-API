from typing import Optional

from pydantic import BaseModel


class FullBodyParams(BaseModel):
    hair_color: Optional[str]
    eye_color: Optional[str]
    skin_color: Optional[str]
    body_type: Optional[str]
    face_type: str
    hair_style: str
    beard: Optional[bool]
    freckles: Optional[bool]
