import cv2
import os
import numpy as np
from tensorflow.keras.utils import to_categorical

data_path = r"C:\Users\91907\OneDrive\Desktop\FaceMaskProject\archive\data"

categories = os.listdir(data_path)
labels = [i for i in range(len(categories))]

label_dict = dict(zip(categories, labels))

print(label_dict)

img_size = 100
data = []
target = []

for category in categories:
    folder_path = os.path.join(data_path, category)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)

        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (img_size, img_size))

            data.append(resized)
            target.append(label_dict[category])

        except:
            pass

data = np.array(data) / 255.0
data = data.reshape(data.shape[0], img_size, img_size, 1)

target = np.array(target)
new_target = to_categorical(target)

np.save('data.npy', data)
np.save('target.npy', new_target)


import numpy as np

data = np.array(data)/255.0
data = np.reshape(data,(data.shape[0], img_size,img_size,1))

target = np.array(target)

from tensorflow.keras.utils import to_categorical
new_target = to_categorical(target)

