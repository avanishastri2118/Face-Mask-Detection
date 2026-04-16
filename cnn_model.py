import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.callbacks import ModelCheckpoint

data = np.load('data.npy')
target = np.load('target.npy')

train_data, test_data, train_target, test_target = train_test_split(
    data, target, test_size=0.1
)

model = Sequential()

model.add(Input(shape=(100, 100, 1)))

model.add(Conv2D(200, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(100, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(50, activation='relu'))
model.add(Dense(2, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
train_data,
train_target,
epochs=10,
callbacks=[checkpoint],
validation_split=0.2
)


checkpoint = ModelCheckpoint(
    'model.keras',
    monitor='val_loss',
    verbose=1,
    save_best_only=True
)

history = model.fit(
    train_data,
    train_target,
    epochs=10,
    validation_split=0.2,
    callbacks=[checkpoint]
)