import numpy as np
import cv2 as cv
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def Image_Results():
    Orig = np.load('Original_Images.npy', allow_pickle=True)
    G_T = np.load('GT.npy', allow_pickle=True)
    Image1 = np.load('CNN.npy', allow_pickle=True)
    Image2 = np.load('VGG-19.npy', allow_pickle=True)
    Image3 = np.load('Resnet-18.npy', allow_pickle=True)
    Image4 = np.load('EUNet++ME.npy', allow_pickle=True)
    segment = np.load('Segmented_Images.npy', allow_pickle=True)
    ind = [0, 1, 2, 3, 4]
    for j in range(5):
        original = Orig[ind[j]]
        GT = G_T[ind[j]]
        image1 = Image1[ind[j]]
        image2 = Image2[ind[j]]
        image3 = Image3[ind[j]]
        image4 = Image4[ind[j]]
        seg = segment[ind[j]]
        Output1 = np.zeros((image1.shape)).astype('uint8')
        ind1 = np.where(image1 > 0)
        Output1[ind1] = 255

        Output2 = np.zeros((image2.shape)).astype('uint8')
        ind2 = np.where(image2 > 0)
        Output2[ind2] = 255

        Output3 = np.zeros((image3.shape)).astype('uint8')
        ind3 = np.where(image3 > 0)
        Output3[ind3] = 255

        Output4 = np.zeros((image4.shape)).astype('uint8')
        ind4 = np.where(image4 > 0)
        Output4[ind4] = 255

        Output5 = np.zeros((seg.shape)).astype('uint8')
        ind5 = np.where(seg > 0)
        Output5[ind5] = 255

        Output6 = np.zeros((GT.shape)).astype('uint8')
        ind6 = np.where(GT > 0)
        Output6[ind6] = 255

        plt.suptitle("Image %d" % ((j + 1)), fontsize=20)
        plt.subplot(2, 3, 1)
        plt.title('Original')
        plt.imshow(original)

        plt.subplot(2, 3, 2)
        plt.title('CNN')
        plt.imshow(Output1)

        plt.subplot(2, 3, 3)
        plt.title('VGG-19')
        plt.imshow(Output2)

        plt.subplot(2, 3, 4)
        plt.title('Resnet-18')
        plt.imshow(Output3)

        plt.subplot(2, 3, 5)
        plt.title('EUNet++ME')
        plt.imshow(Output4)

        plt.subplot(2, 3, 6)
        plt.title('PROPOSED')
        plt.imshow(Output5)
        plt.show(block=False)
        plt.pause(2)
        plt.close()

        cv.imwrite('./Results/Image Results/Original-' + str(j + 1) + '.png',
                   original)
        cv.imwrite('./Results/Image Results/GT-' + str(j + 1) + '.png', GT)
        cv.imwrite('./Results/Image Results/CNN-' + str(j + 1) + '.png', image1)
        cv.imwrite('./Results/Image Results/VGG-19-' + str(j + 1) + '.png',
                   image2)
        cv.imwrite('./Results/Image Results/Resnet-18-' + str(j + 1) + '.png',
                   image3)
        cv.imwrite('./Results/Image Results/EUNet++ME-' + str(j + 1) + '.png',
                   image4)
        cv.imwrite('./Results/Image Results/PROPOSED-' + str(j + 1) + '.png', seg)


if __name__ == '__main__':
    Image_Results()
