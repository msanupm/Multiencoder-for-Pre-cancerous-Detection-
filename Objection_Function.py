import numpy as np
from Evaluation_All import seg_evaluation
from Glob_Vars import Glob_Vars
from Model_EUNet_ME import Model_EUNet_ME


def Objfun_seg(Soln):
    Images = Glob_Vars.Image
    Target = Glob_Vars.GT
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            pred = Model_EUNet_ME(Images, Target, sol)
            Eval = seg_evaluation(pred, Target)
            Fitn[i] = 1 / (Eval[4] + Eval[6])
        return Fitn
    else:
        sol = np.round(Soln).astype(np.int16)
        pred = Model_EUNet_ME(Images, Target, sol)
        Eval = seg_evaluation(pred, Target)
        Fitn = 1 / (Eval[1])  # IOU
        return Fitn