from PIL import Image

from app.ai_functions.model_config import pose_8_model


async def persons_on_photo(image: Image):

    predicts = pose_8_model.predict(image)

    KEYPOINTS = {
        'nose': 0,
        'left_eye': 1,
        'right_eye': 2
    }

    faces = 0

    for pred in predicts:
        if pred.keypoints is None:
            continue

        for person_kpts in pred.keypoints:
            if person_kpts.shape[1] == 0:
                continue

            kpts = person_kpts.data[0]

            nose = kpts[KEYPOINTS['nose']] if len(kpts) > KEYPOINTS['nose'] else None
            left_eye = kpts[KEYPOINTS['left_eye']] if len(kpts) > KEYPOINTS['left_eye'] else None
            right_eye = kpts[KEYPOINTS['right_eye']] if len(kpts) > KEYPOINTS['right_eye'] else None

            has_face = any(p is not None and p[2] > 0.3 for p in [nose, left_eye, right_eye])

            if has_face:
                faces += 1
    return faces
