import os
import cv2 as cv
import pandas as pd
from numpy import matlib
import random as rn
from AOOA import AOOA
from BOA import BOA
from FOA import FOA
from Glob_Vars import Glob_Vars
from Image_results import Image_Results
from Model_CNN import Model_CNN
from Model_EUNet_ME import Model_EUNet_ME
from Model_RESNET import Model_RESNET
from Model_VGG16 import Model_VGG_19
from Objection_Function import Objfun_seg
from PCOA import PCOA
from PROPOSED import PROPOSED
from Plot_Results_Seg import *

# Read Dataset
an = 0
if an == 1:
    path = './Dataset/IARCImageBankColpo'
    ListDir = os.listdir(path)
    CSV_path = './Dataset/Cases Meta data.xlsx'
    Data = pd.read_excel(CSV_path)
    Target = []
    Images = []
    for s in range(len(ListDir)):
        print(s)
        Folder_path = path + '/' + ListDir[s]
        img_dir = os.listdir(Folder_path)
        for m in range(len(img_dir)):
            Img_path = Folder_path + '/' + img_dir[m]
            if img_dir[m][:-5] == Data.iloc[s + 1, 1]:
                text = Data.iloc[s + 1, -3]
                if ';' in text:
                    result = text.split(";")[-1].strip()
                else:
                    result = text
                Target.append(result)
            Img = cv.imread(Img_path)
            Img_re = cv.resize(Img, [512, 512])
            Images.append(Img_re)
    Targ = np.asarray(Target)
    uni, count = np.unique(Targ, return_counts=True)
    tar = np.zeros((Targ.shape[0], len(uni))).astype('int')
    for i in range(len(uni)):
        ind = np.where((Targ == uni[i]))
        tar[ind[0], i] = 1
    np.save('Images.npy', Images)
    np.save('Target.npy', tar)

# Generate Ground_Truth
an = 0
if an == 1:
    Images = np.load('Images.npy', allow_pickle=True)
    GT = []
    for i in range(len(Images)):
        print(i)
        image = Images[i]
        img = np.zeros(image.shape, dtype=np.uint8)
        max_val = np.max(image)
        thresh = max_val - (max_val * 0.2)
        index = np.where(image <= thresh)
        img[index[0], index[1]] = 255
        img = img.astype(np.uint8)
        result = 255 - img
        GT.append(result)
    np.save('Ground_Truth.npy', GT)

# Optimization for Detection
an = 0
if an == 1:
    Image = np.load('Images.npy', allow_pickle=True)
    GT = np.load('Ground_Truth.npy', allow_pickle=True)
    Glob_Vars.Image = Image
    Glob_Vars.GT = GT
    fname = Objfun_seg
    Npop = 10
    Chlen = 4
    max_iter = 50
    xmin = matlib.repmat(([5, 5, 5, 5]), Npop, 1)
    xmax = matlib.repmat(([255, 255, 255, 255]), Npop, 1)
    initsol = np.zeros(xmin.shape)
    for i in range(xmin.shape[0]):
        for j in range(xmin.shape[1]):
            initsol[i, j] = rn.uniform(xmin[i, j], xmax[i, j])

    print('PCOA....')
    [bestfit1, fitness1, bestsol1, Time1] = PCOA(initsol, fname, xmin, xmax, max_iter)

    print('AOOA....')
    [bestfit2, fitness2, bestsol2, Time2] = AOOA(initsol, fname, xmin, xmax, max_iter)

    print('FOA....')
    [bestfit3, fitness3, bestsol3, Time3] = FOA(initsol, fname, xmin, xmax, max_iter)

    print('BOA....')
    [bestfit4, fitness4, bestsol4, Time4] = BOA(initsol, fname, xmin, xmax, max_iter)

    print('PROPOSED....')
    [bestfit5, fitness5, bestsol5, Time5] = PROPOSED(initsol, fname, xmin, xmax, max_iter)

    sol = ([bestsol1, bestsol2, bestsol3, bestsol4, bestsol5])
    fitness = ([fitness1.ravel(), fitness2.ravel(), fitness3.ravel(), fitness4.ravel(), fitness5.ravel()])

    np.save('Bestsol.npy', sol)
    np.save('Fitness.npy', fitness)

# Detection
an = 0
if an == 1:
    Image = np.load('Images', allow_pickle=True)
    Target = np.load('Groundtruth.npy', allow_pickle=True)
    sol = np.load('Bestsol.npy', allow_pickle=True)
    Act = ['Linear', 'Relu', 'Tanh', 'Sigmoid', 'Softmax']
    EV = []
    for m in range(len(Act)):
        EVAL = np.zeros((10, 16))
        for i in range(5):  # for all algorithms
            EVAL[i, :], Images = Model_EUNet_ME(Image, Target, sol[i].astype('int'), Act[m])
        EVAL[5, :] = Model_CNN(Image, Target, Act[m])
        EVAL[6, :] = Model_VGG_19(Image, Target, Act[m])
        EVAL[7, :] = Model_RESNET(Image, Target, Act[m])
        EVAL[8, :] = Model_EUNet_ME(Image, Target, Act[m])
        EVAL[9, :] = EVAL[4, :]
        EV.append(EVAL)
        np.save('Segmented_Images.npy', Images)
    np.save('Eval_Seg.npy', EV)

Image_Results()
plot_results_conv()
Plot_Results()
plot_results_seg_table()
Plot_Results_seg()