
import os
import copy
import random
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LinearRegression



from dataset import gen_data_kd
from algorithm import pccs_select
from common import eval, partial_conjunction_criterion, choose_boundary_for_partial_conjunction


# ---------------------------------------------------------------------------
# Experiment utilities
# ---------------------------------------------------------------------------



def build_model(modelid):
    if modelid == 1:
        return LinearRegression()
    raise NotImplementedError(f"Unknown modelid: {modelid}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description='Partial Conjunction Conformal Selection (PCCS)')
parser.add_argument('beginseed', type=int)
parser.add_argument('endseed', type=int)
parser.add_argument('ntrain', type=int)
parser.add_argument('ncalib', type=int)
parser.add_argument('ntest', type=int)
parser.add_argument('modelid', type=int)
parser.add_argument('setting', type=int)
parser.add_argument('shape', type=int)
parser.add_argument('y_dim', type=int)
parser.add_argument('x_dim', type=int)
parser.add_argument('u', type=int)          # conjunction threshold r
parser.add_argument('case', type=str)
parser.add_argument('target_q', type=float)
parser.add_argument('q', type=float)
parser.add_argument('covar', type=float)
args = parser.parse_args()

r = args.u
sigma = 0.5
M = 1000.0

if args.y_dim not in [2, 5, 10, 30, 50]:
    raise NotImplementedError

all_df = pd.DataFrame()

for seed in tqdm(range(args.beginseed, args.endseed + 1)):
    random.seed(seed)
    np.random.seed(seed)

    # Data
    Xtrain, Ytrain = gen_data_kd(args.setting, args.y_dim, args.ntrain, sigma, args.covar, args.x_dim)
    Xcalib, Ycalib = gen_data_kd(args.setting, args.y_dim, args.ncalib, sigma, args.covar, args.x_dim)
    Xvalid, Yvalid = gen_data_kd(args.setting, args.y_dim, args.ncalib, sigma, args.covar, args.x_dim)
    Xtest, Ytest = gen_data_kd(args.setting, args.y_dim, args.ntest, sigma, args.covar, args.x_dim)

    # Standardize responses using training statistics
    y_mean = Ytrain.mean(axis=0)
    y_std = Ytrain.std(axis=0)
    y_std = np.where(y_std == 0, 1, y_std)
    Ytrain = (Ytrain - y_mean) / y_std
    Ycalib = (Ycalib - y_mean) / y_std
    Yvalid = (Yvalid - y_mean) / y_std
    Ytest = (Ytest - y_mean) / y_std

    # Target region threshold chosen on an independent validation set
    c, rate = choose_boundary_for_partial_conjunction(Yvalid, r, target_rate=args.target_q)

    # Fit predictors {f_k} on the training set only
    reg = copy.deepcopy(build_model(args.modelid))
    reg.fit(Xtrain, Ytrain)
    Ypred_calib = reg.predict(Xcalib)
    Ypred_test = reg.predict(Xtest)

    # PCCS
    pccs_sel = pccs_select(Ycalib, Ypred_calib, Ypred_test, c, r, args.q, M)
    pccs_fdp, pccs_power = eval(
        lambda y: partial_conjunction_criterion(y, c, r),
        Ytest,
        pccs_sel,
    )

    all_df = pd.concat((all_df, pd.DataFrame({
        'pccs_FDP': [pccs_fdp],
        'pccs_power': [pccs_power],
    })))

os.makedirs('results', exist_ok=True)
all_df.to_csv(os.path.join(
    'results',
    f"PCCS Difficulty={args.target_q} case={args.case}, setting={args.setting}, shape={args.shape}, "
    f"xdim={args.x_dim}, ydim={args.y_dim}, u={args.u}, q={args.q}, modelid={args.modelid}, "
    f"ntest={args.ntest}, ntrain={args.ntrain}, covar={args.covar}, ncalib={args.ncalib}, "
    f"seed={args.beginseed}_{args.endseed}.csv"
))

