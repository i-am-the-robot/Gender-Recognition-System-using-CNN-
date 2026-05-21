#I used this to import the Libraries I needed

import os
import pandas as pd
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, MaxPooling2D, Input, Conv2D, GlobalAveragePooling2D 
from tensorflow.keras.layers import Dense, Flatten, MaxPooling2D, Input, Conv2D, GlobalAveragePooling2D 

#I used thi to import the training .csv data

trainDF = pd.read_csv(r"/kaggle/input/datasets/salisutitilolakazeem/rda212-practical/eye_gender_data/eye_gender_data/Training_set.csv") 
trainDF.head()


#I used this to set the training image folder path and confirm the images are loaded

trainPath = r"/kaggle/input/datasets/salisutitilolakazeem/rda212-practical/eye_gender_data/eye_gender_data/train"

os.listdir(trainPath)[:5]

cv2.imread(r"/kaggle/input/datasets/salisutitilolakazeem/rda212-practical/eye_gender_data/eye_gender_data/train/Image_1.jpg")


#I used this to load, resize and normalize the images and collect their labels

xTrain =[]
yTrain =[]
for imgFile in os.listdir(trainPath):
    imgPath = fr"{trainPath}/{imgFile}"
    try:
        image = cv2.imread(imgPath)
        image = cv2.resize(image,(30,30))
        image = image/255
        xTrain.append(image)
        imageRow = trainDF[trainDF['filename'] == imgFile]
        yTrain.append(imageRow["label"].values[0])

    except:
        pass


#I used this to split the data into training and test sets since there was no separate test folder

xTrain, xTest, yTrain, yTest = train_test_split(
    np.array(xTrain), np.array(yTrain), test_size=0.2, random_state=42 
)

#I used this to encode the string labels into numbers (male=1, female=0)

yTrain = (yTrain == "male").astype(int)
yTest = (yTest == "male").astype(int)


#I used this to build the deep learning model architecture

inPut = Input(shape=(30, 30, 3))
x = Conv2D(16, (3,3), activation = "relu")(inPut)
x = Conv2D(32, (3,3), activation = "relu")(x)
x = MaxPooling2D()(x)
x = Conv2D(32, (3,3), activation = "relu")(x)
x = Conv2D(64, (3,3), activation = "relu")(x)
x = MaxPooling2D()(x)
x = GlobalAveragePooling2D()(x)
x = Dense(32, activation = "relu")(x)
x = Dense(16, activation = "relu")(x)
outPut = Dense(units=1, activation = "sigmoid", name ="output")(x)

model = Model(inputs=inPut, outputs=outPut)
model.summary()


#I used this to compile the model with adam optimizer and binary crossentropy loss

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


#I used this to train the model on the training data.

model.fit(xTrain, yTrain, epochs=25, validation_split=0.25, verbose=1)

# at 10 epochs:  Epoch 10/10 173/173 ━━━━━━━━━━━━━━━━━━━━ 1s 4ms/step - accuracy: 0.9101 - loss: 0.2214 - val_accuracy: 0.8888 - val_loss: 0.2605
# at 20 epochs : Epoch 20/20 173/173 ━━━━━━━━━━━━━━━━━━━━ 1s 5ms/step - accuracy: 0.9486 - loss: 0.1381 - val_accuracy: 0.8937 - val_loss: 0.2738
# at 25 epochs: Epoch 25/25 173/173 ━━━━━━━━━━━━━━━━━━━━ 1s 4ms/step - accuracy: 0.9545 - loss: 0.1044 - val_accuracy: 0.8986 - val_loss: 0.2708
# So, I used 25 epochs.


#I used this to evaluate the model performance on the test set

model.evaluate(xTest[:10], yTest[:10])


#I used this to get the predicted probabilities on test images

proba = model.predict(xTest[:2])


#I used this to convert the probabilities to binary predictions (male or female)

yPred = [1 if p >= 0.5 else 0 for p in proba.flatten()]
yPred


#I used this to print the predicted and actual labels for each test image

labelMap = {0: "female", 1: "male"}
for i, pred in enumerate(yPred):
    print(f"Image {i+1}: predicted = {labelMap[pred]},  actual = {labelMap[yTest[i]]}")
    
# Prediction on the external image:
# Image 1: predicted = male,  actual = male
# Image 2: predicted = female,  actual = female
    

#I used this to test the model on a single new image from my directory

img = cv2.imread(r"/kaggle/input/datasets/salisutitilolakazeem/eye-data/right-man-s-eye.jpg")
img = cv2.resize(img, (30,30))
img = img / 255.0
img = np.expand_dims(img, axis=0)

proba = model.predict(img)
yPred = 1 if proba[0][0] >= 0.5 else 0
print(f"Predicted gender: {labelMap[yPred]}")

# Prediction on the external image:
# 1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 44ms/step 
# Predicted gender: male