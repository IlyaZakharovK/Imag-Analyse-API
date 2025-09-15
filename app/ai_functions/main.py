from PIL import Image
from fastapi import HTTPException

from app.ai_functions.funcs.beard_detection import detect_beard
from app.ai_functions.funcs.body_segments_detection import body_segments_detection
from app.ai_functions.funcs.body_type_classification import get_body_type, gender_predict
from app.ai_functions.funcs.color_detection_class import color_identify
from app.ai_functions.funcs.face_classification import face_class_prediction
from app.ai_functions.funcs.freckles_detection import freckles_predict
from app.ai_functions.funcs.hair_classification import hair_predict
from app.ai_functions.model_config import preprocess_image
from app.pyd_models.full_body_params_model import FullBodyParams


async def process_photo(image: Image) -> FullBodyParams or HTTPException:

    _, has_body = await body_segments_detection(image)
    processed_image = preprocess_image(image)

    body_type = None

    if has_body:
        body_type = await get_body_type(processed_image)


    freckles = await freckles_predict(processed_image)


    gender = await gender_predict(processed_image)

    beard = None

    if gender == "male":
        beard = await detect_beard(image)

    hair = await hair_predict(processed_image)

    colors = await color_identify(image)
    face = await face_class_prediction(image)

    return FullBodyParams(
        hair_color=colors['hair'],
        eye_color=colors['eye'],
        skin_color=colors['skin'],
        body_type=body_type,
        face_type=face,
        hair_style=hair,
        beard=beard,
        freckles=freckles
    )
