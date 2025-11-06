import numpy as np
import cv2 as cv
from keras.applications import ResNet50
from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from Evaluation_All import seg_evaluation


def Model_RESNET(train_data, train_target, sol=None):
    if sol is None:
        sol = [64, 5]
    IMG_SIZE = [224, 224, 3]
    Feat1 = np.zeros((train_data.shape[0], IMG_SIZE[0], IMG_SIZE[1] * IMG_SIZE[2]))
    for i in range(train_data.shape[0]):
        Feat1[i, :] = cv.resize(train_data[i], (IMG_SIZE[1] * IMG_SIZE[2], IMG_SIZE[0]))[:, :, 0]
    train_data = Feat1.reshape(Feat1.shape[0], IMG_SIZE[0], IMG_SIZE[1], IMG_SIZE[2])
    base_model = Sequential()
    base_model.add(ResNet50(sol, include_top=False, weights='imagenet', pooling='max', epoch=sol[1]))
    base_model.add(Dense(units=train_target.shape[1], activation='ReLU'))
    base_model.compile(loss='binary_crossentropy', metrics=['acc'])
    base_model.fit(train_data, train_target)
    pred_img = np.round(base_model.predict(train_data)).astype('int')
    ret_img = pred_img[:, :, :, 0]
    Eval = seg_evaluation(ret_img, train_target)
    return Eval
