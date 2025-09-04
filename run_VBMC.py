from pyvbmc import VBMC
import numpy as np

from bav_model import BAVModel

# Global variable 
RHO_A = 4/3

# means of parameters / differences
mean_low, std_low = 0.0, 1.5 
diff_ML, std_ML = 1.0, 1.0
diff_MH, std_HM = 0.75, 0.5
mean_A, std_A = 1.75, 0.5
mean_S, std_S = 2.5, 1.0
mean_M, std_M = 0.0, 0.5
mean_logit, std_logit = 1.5, 1.5

# PLB 3 STDs below mean
min_low = mean_low - 3*std_low
min_med = mean_low + diff_ML - 3*np.sqrt(std_low**2 + std_ML**2)
min_high = mean_low + diff_ML + diff_MH - 3*np.sqrt(std_low**2 + std_ML**2 + std_HM**2)
min_A = mean_A - 3*std_A 
min_S = mean_S - 3*std_S
min_M = mean_M - 3*std_M
min_logit = mean_logit - 3*std_logit

# PUB 3 STDs above mean
max_low = mean_low + 3*std_low
max_med = mean_low + diff_ML + 3*np.sqrt(std_low**2 + std_ML**2)
max_high = mean_low + diff_ML + diff_MH + 3*np.sqrt(std_low**2 + std_ML**2 + std_HM**2)
max_A = mean_A + 3*std_A 
max_S = mean_S + 3*std_S
max_M = mean_M + 3*std_M
max_logit = mean_logit + 3*std_logit

LB = -np.ones((7))*np.inf
UB = -np.ones((7))*np.inf
PLB = np.array([min_low, min_med, min_high, min_A, min_S, min_M, min_logit])
PUB = np.array([max_low, max_med, max_high, max_A, max_S, max_M, max_logit])
x0 = np.random.uniform(PLB, PUB)

model = BAVModel(sbj = 0, 
                 RHO_A = RHO_A, 
                 data_path= "bav_data.mat")

vbmc = VBMC(log_density = model.log_joint, 
            lower_bounds = LB, 
            upper_bounds = UB, 
            plausible_lower_bounds = PLB, 
            plausible_upper_bounds = PUB, 
            x0 = x0)

vp, _ = vbmc.optimize()

vp.save()