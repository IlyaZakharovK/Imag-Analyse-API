from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
import io

from app.ai_functions.main import process_photo
from app.ai_functions.funcs.person_on_photo import persons_on_photo
from app.pyd_models.check_face_model import CheckFaceModel
from app.pyd_models.full_body_params_model import FullBodyParams

api = FastAPI()


@api.post('/api/ai/check/', response_model=CheckFaceModel)
async def check_human_on_photo(file: UploadFile = File(...)):
    content = await file.read()

    image = Image.open(io.BytesIO(content))

    persons_counts = await persons_on_photo(image)

    if persons_counts == 0:
        raise HTTPException(status_code=404, detail="No face detected")

    return CheckFaceModel(
        on_photo=persons_counts > 0,
        persons_count=persons_counts,
    )


@api.post('/api/ai/params/identification', response_model=FullBodyParams)
async def identification(file: UploadFile = File(...)):
    content = await file.read()

    image = Image.open(io.BytesIO(content))

    result = await process_photo(image)

    if isinstance(result, FullBodyParams):
        return result
    raise result
