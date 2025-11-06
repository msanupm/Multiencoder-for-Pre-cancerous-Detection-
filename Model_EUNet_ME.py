from keras.src.layers import Concatenate
from spektral.layers import GCNConv
from keras.models import Model, Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.applications import ResNet50
from keras import Input, Model
from keras.layers import Conv2D, Conv2DTranspose, concatenate, Dropout, Dense, LayerNormalization, MultiHeadAttention
from keras.applications import EfficientNetB0
import numpy as np
import cv2 as cv
from Evaluation_All import seg_evaluation


def Model_GCNN(train_data, train_target, Act,  sol):
    print('GCNN')

    # Convert input data to float32 and normalize
    X_train = train_data.astype('float32') / 255

    # Define GCNN model
    input_node_features = Input(shape=(X_train.shape[1],))
    graph_input = Input(shape=(X_train.shape[0],))  # Adjacency matrix

    x = GCNConv(32, activation='relu')([input_node_features, graph_input])
    x = Dropout(0.5)(x)
    x = GCNConv(64, activation='relu')([x, graph_input])
    x = Dropout(0.5)(x)
    x = Flatten()(x)

    # Extract Features
    feature_layer = Dense(sol, activation='relu')(x)

    # Classification Layer
    output = Dense(train_target.shape[1], activation=Act)(feature_layer)

    model = Model(inputs=[input_node_features, graph_input], outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train model
    model.fit(X_train, train_target, epochs=15, batch_size=64, validation_split=0.1)

    # Get predictions
    pred = model.predict(X_train)

    # Binarize predictions
    min_val, max_val = np.min(pred), np.max(pred)
    avg = (min_val + max_val) / 2
    pred[pred >= avg] = 1
    pred[pred < avg] = 0

    # Feature Extraction
    feature_extractor = Model(inputs=model.input, outputs=feature_layer)
    extracted_features = feature_extractor.predict(X_train)

    return extracted_features


def VGG_19_FeatureExtractor(sol):
    model = Sequential()
    model.add(Conv2D(input_shape=(32, 32, 3), filters=64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Conv2D(filters=sol, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=sol, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=sol, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    model.add(Flatten())  # This is the feature representation layer

    # Create a new model that outputs features from the Flatten layer
    feature_extractor = Model(inputs=model.input, outputs=model.layers[-1].output)
    return feature_extractor


def VGG19(Train_Data, sol):
    IMG_SIZE = 32
    Train_X = np.zeros((Train_Data.shape[0], IMG_SIZE, IMG_SIZE, 3))
    for i in range(Train_Data.shape[0]):
        Train_X[i] = np.resize(Train_Data[i], (IMG_SIZE, IMG_SIZE, 3))

    feature_extractor = VGG_19_FeatureExtractor(sol)
    features = feature_extractor.predict(Train_X)  # Extract feature vectors
    return features  # Returns extracted feature vectors


def Extract_ResNet_Features(train_data, sol):
    IMG_SIZE = (224, 224)  # ResNet50 input size
    train_resized = np.zeros((train_data.shape[0], IMG_SIZE[0], IMG_SIZE[1], 3))

    # Resize images to 224x224 for ResNet50
    for i in range(train_data.shape[0]):
        train_resized[i] = cv.resize(train_data[i], IMG_SIZE)

    # Load ResNet50 without the top classification layer
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='max')

    # Create a model that outputs features from the 'pooling' layer
    feature_extractor = Model(inputs=base_model.input, outputs=base_model.output)

    # Extract features
    features = feature_extractor.predict(train_resized)

    return features  # Shape: (num_samples, 2048)


def transformer_block(inputs, num_heads=4, key_dim=64):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(inputs, inputs)
    attn_output = LayerNormalization()(attn_output + inputs)
    ffn_output = Dense(inputs.shape[-1], activation='relu')(attn_output)
    ffn_output = LayerNormalization()(ffn_output + attn_output)
    return ffn_output


def transformer_efficient_unet_plus_plus(sol, input_shape=(256, 256, 3), num_classes=1):
    inputs = Input(shape=input_shape)

    # EfficientNet as Encoder Backbone
    base_model = EfficientNetB0(include_top=False, input_tensor=inputs, weights='imagenet')
    skip_connections = [base_model.get_layer(name).output for name in
                        ["block2a_expand_activation", "block3a_expand_activation", "block4a_expand_activation",
                         "block6a_expand_activation"]]

    conv5_0 = base_model.output  # Bottleneck

    # Decoder with Transformer Blocks
    up4_1 = Conv2DTranspose(512, 2, strides=(2, 2), padding='same')(conv5_0)
    conv4_1 = transformer_block(concatenate([up4_1, skip_connections[3]], axis=3))

    up3_2 = Conv2DTranspose(256, 2, strides=(2, 2), padding='same')(conv4_1)
    conv3_2 = transformer_block(concatenate([up3_2, skip_connections[2]], axis=3))

    up2_3 = Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(conv3_2)
    conv2_3 = transformer_block(concatenate([up2_3, skip_connections[1]], axis=3))

    up1_4 = Conv2DTranspose(sol, 2, strides=(2, 2), padding='same')(conv2_3)
    conv1_4 = transformer_block(concatenate([up1_4, skip_connections[0]], axis=3))

    outputs = Conv2D(num_classes, 1, activation='sigmoid')(conv1_4)
    model = Model(inputs=inputs, outputs=outputs)
    return model


def Model_EUNet_ME(Image, Target, Act, sol=None):
    if sol is None:
        sol = [5, 5, 5, 5]
    GCNN_Feature = Model_GCNN(Image, Target, Act, sol[1])
    VGG19_Feature = VGG19(Image, sol[2])
    Resnet_Feature = Extract_ResNet_Features(Image, sol[2])
    merged_features = Concatenate()([GCNN_Feature, VGG19_Feature, Resnet_Feature])

    IMG_SIZE = 256
    X_train = np.zeros((merged_features.shape[0], IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    Y_train = np.zeros((Target.shape[0], IMG_SIZE, IMG_SIZE, 1), dtype=np.uint8)

    for i in range(Image.shape[0]):
        X_train[i] = cv.resize(Image[i], (IMG_SIZE, IMG_SIZE))

    for i in range(Target.shape[0]):
        temp = cv.resize(Target[i], (IMG_SIZE, IMG_SIZE)).reshape((IMG_SIZE, IMG_SIZE, 1))
        Y_train[i] = np.where(temp < 0.5, 0, 1)

    model = transformer_efficient_unet_plus_plus(sol=sol[0])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, Y_train, epochs=10, batch_size=8, validation_split=0.1)

    pred_img = model.predict(X_train)
    ret_img = pred_img[:, :, :, 0]
    Eval = seg_evaluation(ret_img, Y_train)
    return Eval, ret_img
