from PIL import Image

from app.ai_functions.model_config import pose_8_model


async def body_segments_detection(image: Image):

    results = pose_8_model.predict(image)

    KEYPOINTS = {
        'nose': 0,
        'left_eye': 1,
        'right_eye': 2,
        'left_shoulder': 5,
        'right_shoulder': 6,
        'left_hip': 11,
        'right_hip': 12
    }

    has_body = False
    has_face = False

    for result in results:
        if result.keypoints is None:
            continue

        for person_kpts in result.keypoints:
            if person_kpts.shape[1] == 0:
                continue

            kpts = person_kpts.data[0]

            body_points = [
                kpts[KEYPOINTS['left_shoulder']] if len(kpts) > KEYPOINTS['left_shoulder'] else None,
                kpts[KEYPOINTS['right_shoulder']] if len(kpts) > KEYPOINTS['right_shoulder'] else None,
                kpts[KEYPOINTS['left_hip']] if len(kpts) > KEYPOINTS['left_hip'] else None,
                kpts[KEYPOINTS['right_hip']] if len(kpts) > KEYPOINTS['right_hip'] else None
            ]

            has_body = all(p is not None and p[2] > 0.3 for p in body_points[:2]) and any(p is not None and p[2] > 0.3 for p in body_points[2:])

            nose = kpts[KEYPOINTS['nose']] if len(kpts) > KEYPOINTS['nose'] else None
            left_eye = kpts[KEYPOINTS['left_eye']] if len(kpts) > KEYPOINTS['left_eye'] else None
            right_eye = kpts[KEYPOINTS['right_eye']] if len(kpts) > KEYPOINTS['right_eye'] else None

            has_face = all(p is not None and p[2] > 0.3 for p in [nose, left_eye, right_eye])

            return has_face,  has_body
    return has_face, has_body