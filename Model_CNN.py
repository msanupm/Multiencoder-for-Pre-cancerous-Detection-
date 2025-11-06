from keras import Sequential
import numpy as np
from keras.layers import Dropout, Conv2D, MaxPooling2D, Flatten, Dense
from Evaluation_All import seg_evaluation


def Model_CNN(train_data, train_target, Act):
    print('CNN')
    IMG_SIZE = 28
    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    X_train = Train_X.astype('float32') / 255
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(train_target.shape[1], activation=Act)
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(X_train, train_target, epochs=15, batch_size=64, validation_split=0.1)

    pred_img = model.predict(X_train).astype('int')
    ret_img = pred_img[:, :, :, 0]
    Eval = seg_evaluation(train_target, ret_img)
    return Eval

