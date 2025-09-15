import asyncio

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from face_parsing.model import BiSeNet
from matplotlib import pyplot as plt
from mtcnn import MTCNN
from sklearn.cluster import KMeans


class ColorAnalyzer:
    def __init__(self, img, model_path='app/models/79999_iter.pth'):
        self.net = BiSeNet(n_classes=19)
        self.net.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.net.eval()

        self.img = img

        # Цветовые диапазоны для волос
        self.hair_color_ranges = {
            "platinum blond": ((180, 180, 200), (255, 220, 255)),  # платиновый блонд
            "light blond": ((180, 180, 160), (255, 220, 210)),  # светлый блонд
            "dark blond": ((160, 150, 120), (200, 180, 160)),  # темный блонд
            "strawberry blond": ((150, 120, 100), (190, 170, 150)),  # рыжеватый блонд
            "light russ": ((150, 110, 90), (190, 150, 140)),  # светлый шатен
            "dark russ": ((120, 90, 70), (160, 120, 100)),  # темный шатен
            "light red": ((120, 50, 40), (160, 100, 80)),  # светлый рыжий
            "vibrant red": ((100, 70, 50), (140, 120, 90)),  # ярко-рыжий
            "auburn": ((80, 50, 30), (120, 80, 70)),  # каштаново-рыжий
            "light brown": ((80, 50, 40), (120, 80, 90)),  # светлый коричневый
            "chestnut": ((50, 40, 30), (90, 70, 70)),  # каштановый
            "dark brown": ((30, 30, 20), (60, 50, 50)),  # темно-коричневый
            "light brunette": ((20, 20, 15), (40, 40, 40)),  # светлый брюнет
            "brunette": ((10, 10, 5), (30, 30, 30)),  # брюнет
            "dark brunette": ((0, 0, 0), (15, 15, 15)),  # темный брюнет
            "black": ((0, 0, 0), (10, 10, 10)),  # черный
            "gray": ((120, 120, 120), (180, 180, 180)),  # седой
            "salt and pepper": ((80, 80, 80), (150, 150, 150)),  # седина с примесью
            "white": ((200, 200, 200), (255, 255, 255))  # белый (полная седина)
        }

        # Цветовые диапазоны для кожи (в HSV)
        self.skin_color_ranges = {
            'light': ((0, 10, 60), (25, 100, 255)),  # Светлая
            'dark-skinned': ((5, 25, 40), (25, 150, 200)),  # Средняя
            'dark one': ((0, 30, 20), (25, 150, 120)),  # Тёмная
            'black': ((0, 30, 0), (25, 150, 50)),  # Очень тёмная
            'yellow': ((15, 30, 50), (35, 150, 200)),  # Жёлтая
            'аmerindian': ((0, 50, 50), (10, 200, 200))  # Красноватая
        }

        self.detector = MTCNN()

        # Определение цветовых диапазонов HSV для цветов глаз
        self.class_name = ("blue", "blue gray", "light blue", "gray", "light gray", "dark gray",
                           "brown", "light brown", "dark brown", "brown gray", "brown black",
                           "green", "green gray", "hazel", "amber", "other")

        self.EyeColor = {
            self.class_name[0]: ((166, 21, 50), (240, 100, 85)),  # blue
            self.class_name[1]: ((166, 2, 25), (300, 20, 75)),  # blue gray
            self.class_name[2]: ((180, 10, 70), (220, 50, 90)),  # light blue
            self.class_name[3]: ((0, 0, 25), (360, 5, 65)),  # gray
            self.class_name[4]: ((0, 0, 60), (360, 5, 85)),  # light gray
            self.class_name[5]: ((0, 0, 10), (360, 5, 25)),  # dark gray
            self.class_name[6]: ((2, 20, 20), (40, 100, 60)),  # brown
            self.class_name[7]: ((20, 30, 40), (40, 70, 80)),  # light brown
            self.class_name[8]: ((0, 50, 10), (30, 100, 30)),  # dark brown
            self.class_name[9]: ((20, 3, 30), (65, 60, 60)),  # brown gray
            self.class_name[10]: ((0, 10, 5), (40, 40, 25)),  # brown black
            self.class_name[11]: ((60, 21, 50), (165, 100, 85)),  # green
            self.class_name[12]: ((60, 2, 25), (165, 20, 65)),  # green gray
            self.class_name[13]: ((30, 30, 30), (50, 60, 80)),  # hazel
            self.class_name[14]: ((30, 50, 50), (50, 100, 90))  # amber
        }

        # Только класс лица (1)
        self.skin_classes = [1]

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def classify_hair_color(self, rgb):
        """Классифицирует цвет волос по RGB"""
        for name, (lower, upper) in self.hair_color_ranges.items():
            if all(lower[i] <= rgb[i] <= upper[i] for i in range(3)):
                return name
        return "other"

    def classify_skin_color(self, hsv):
        """Классифицирует цвет кожи по HSV"""
        for name, (lower, upper) in self.skin_color_ranges.items():
            if all(lower[i] <= hsv[i] <= upper[i] for i in range(3)):
                return name
        return "other"

    def get_parsing(self, image):
        """Получает карту сегментации"""
        img_tensor = self.transform(image).unsqueeze(0)
        with torch.no_grad():
            out = self.net(img_tensor)[0]
        return out.squeeze(0).cpu().numpy().argmax(0)

    def get_hair_mask(self, parsing):
        """Получает маску волос (класс 17)"""
        return (parsing == 17).astype(np.uint8) * 255

    def get_skin_mask(self, parsing):
        """Получаем маску только лица (класс 1)"""
        return (parsing == 1).astype(np.uint8) * 255

    def refine_mask(self, mask):
        """Улучшаем маску с проверкой типа данных"""
        kernel = np.ones((5, 5), np.uint8)
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def get_dominant_color(self, image, mask, n_clusters=3):
        """Определяет доминирующий цвет методом K-Means"""
        pixels = image[mask == 255].reshape(-1, 3)
        if len(pixels) == 0:
            return None
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        kmeans.fit(pixels)
        return kmeans.cluster_centers_[np.argmax(np.bincount(kmeans.labels_))].astype(int)

    def analyze_hair(self, visualize=False):
        """Анализирует цвет волос"""
        image = self.img.resize((512, 512), Image.BILINEAR)
        img_np = np.array(image)

        parsing = self.get_parsing(image)
        mask = self.get_hair_mask(parsing)
        mask = self.refine_mask(mask)

        dominant_color = self.get_dominant_color(img_np, mask)
        if dominant_color is None:
            print("Не удалось определить цвет волос!")
            return None

        color_name = self.classify_hair_color(dominant_color)

        if visualize:
            self._visualize_hair_results(img_np, mask, dominant_color, color_name)

        return {
            'color_rgb': dominant_color.tolist(),
            'color_name': color_name if color_name != "other" else None
        }

    def analyze_skin(self, visualize=False):
        """Анализирует цвет кожи"""
        image = self.img.resize((512, 512), Image.BILINEAR)
        img_np = np.array(image)

        parsing = self.get_parsing(image)
        mask = self.get_skin_mask(parsing)
        mask = self.refine_mask(mask)

        dominant_color = self.get_dominant_color(img_np, mask)
        if dominant_color is None:
            print("Не удалось определить цвет кожи!")
            return None

        # Конвертация в HSV
        dominant_color_hsv = cv2.cvtColor(np.uint8([[dominant_color]]), cv2.COLOR_RGB2HSV)[0][0]
        color_name = self.classify_skin_color(dominant_color_hsv)

        if visualize:
            self._visualize_skin_results(img_np, mask, dominant_color, color_name)

        return {
            'color_rgb': dominant_color.tolist(),
            'color_hsv': dominant_color_hsv.tolist(),
            'color_name': color_name
        }

    def _visualize_hair_results(self, image, mask, color, color_name):
        """Визуализация результатов для волос"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.imshow(mask, alpha=0.3)
        plt.title("Маска волос")

        plt.subplot(1, 2, 2)
        color_block = np.zeros((100, 100, 3), dtype=np.uint8)
        color_block[:, :] = color
        plt.imshow(color_block)
        plt.title(f"{color_name}\nRGB: {color}")
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    def _visualize_skin_results(self, image, mask, color, color_name):
        """Визуализация результатов для кожи"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.imshow(mask, alpha=0.3)
        plt.title("Маска кожи")

        plt.subplot(1, 2, 2)
        color_block = np.zeros((100, 100, 3), dtype=np.uint8)
        color_block[:, :] = color
        plt.imshow(color_block)
        plt.title(f"{color_name}\nRGB: {color}")
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    def check_color(self, hsv, color):
        """Проверяет, попадает ли HSV-значение в заданный диапазон цвета"""
        return (color[0][0] <= hsv[0] <= color[1][0] and
                color[0][1] <= hsv[1] <= color[1][1] and
                color[0][2] <= hsv[2] <= color[1][2])


    def find_class(self, hsv):
        """Определяет класс цвета глаз по HSV-значению"""
        for i, color_name in enumerate(self.class_name[:-1]):
            if self.check_color(hsv, self.EyeColor[color_name]):
                return i
        return len(self.class_name) - 1  # "Other"


    def analyze_eye_color(self, show_result=False, save_result=False):
        """
        Анализирует цвет глаз на изображении по заданному пути

        Параметры:
        ----------
        image_path : str
            Путь к изображению для анализа
        show_result : bool, optional
            Показывать ли результат с разметкой (по умолчанию False)
        save_result : bool or str, optional
            Сохранять ли результат. Если строка - путь для сохранения (по умолчанию False)

        Возвращает:
        -----------
        dict
            Словарь с результатами анализа:
            - 'dominant_color': доминирующий цвет глаз
            - 'color_percentage': словарь с процентами для каждого цвета
            - 'success': успешно ли выполнен анализ
            - 'message': дополнительное сообщение
        """
        result = {
            'dominant_color': None,
            'color_percentage': {},
            'success': False,
            'message': ''
        }

        try:
            # Загрузка изображения
            image = cv2.cvtColor(np.array(self.img), cv2.COLOR_RGB2BGR)

            # Конвертация в HSV
            imgHSV = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, w = image.shape[:2]
            imgMask = np.zeros((h, w), dtype=np.uint8)

            # Детекция лица и глаз
            detections = self.detector.detect_faces(image)
            if not detections:
                result['message'] = 'Warning: Can not detect any face in the input image!'
                return result

            # Получение координат глаз
            bounding_box = detections[0]['box']
            left_eye = detections[0]['keypoints']['left_eye']
            right_eye = detections[0]['keypoints']['right_eye']

            # Расчет радиуса глаз
            eye_distance = np.linalg.norm(np.array(left_eye) - np.array(right_eye))
            eye_radius = max(int(eye_distance / 15), 1)  # минимальный радиус 1

            # Создание маски глаз
            cv2.circle(imgMask, left_eye, eye_radius, 255, -1)
            cv2.circle(imgMask, right_eye, eye_radius, 255, -1)

            # Подсчет голосов для каждого цвета
            eye_class = np.zeros(len(self.class_name), dtype=np.float64)

            # Получаем координаты пикселей, где маска = 255
            ys, xs = np.where(imgMask == 255)

            for y, x in zip(ys, xs):
                eye_class[self.find_class(imgHSV[y, x])] += 1

            # Определение доминирующего цвета
            main_color_index = np.argmax(eye_class[:len(eye_class) - 1])
            total_vote = eye_class.sum()

            if total_vote > 0:
                # Формирование результатов
                result['dominant_color'] = self.class_name[main_color_index]
                result['color_percentage'] = {self.class_name[i]: round(eye_class[i] / total_vote * 100, 2)
                                              for i in range(len(self.class_name))}
                result['success'] = True
            else:
                result['message'] = 'No eye pixels detected in the mask'

            # Визуализация результатов (если нужно)
            if show_result or save_result:
                # Рисуем прямоугольник вокруг лица
                cv2.rectangle(image,
                              (bounding_box[0], bounding_box[1]),
                              (bounding_box[0] + bounding_box[2], bounding_box[1] + bounding_box[3]),
                              (255, 155, 255), 2)

                # Рисуем круги вокруг глаз
                cv2.circle(image, left_eye, eye_radius, (0, 155, 255), 1)
                cv2.circle(image, right_eye, eye_radius, (0, 155, 255), 1)

                # Добавляем текст с доминирующим цветом
                label = f'Dominant Eye Color: {self.class_name[main_color_index]}'
                cv2.putText(image, label, (left_eye[0] - 10, left_eye[1] - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (155, 255, 0))

                if show_result:
                    cv2.imshow('EYE-COLOR-DETECTION', image)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()

                if save_result:
                    save_path = 'result.jpg' if isinstance(save_result, bool) else save_result
                    cv2.imwrite(save_path, image)

        except Exception as e:
            result['message'] = f'Error during processing: {str(e)}'
            print(f"Detailed error: {e}")  # Для отладки

        return result


async def color_identify(image: Image):
    analyzer = ColorAnalyzer(image)

    hair_result = analyzer.analyze_hair(visualize=False)
    skin_result = analyzer.analyze_skin(visualize=False)
    eye_color = analyzer.analyze_eye_color(show_result=False)

    return {
        "hair": hair_result['color_name'] if hair_result else None,
        "skin": skin_result['color_name'] if skin_result else None,
        "eye": eye_color['dominant_color']
        if eye_color['color_percentage']['other'] == 100
        else 'other'
        if eye_color['success'] else None,
    }


async def main():
    analyzer = Image.open(r"C:\Users\User\PycharmProjects\Neyro40k\imgs\i.jpg")

    res = await color_identify(analyzer)

    print(res)

if __name__ == "__main__":
    asyncio.run(main())
