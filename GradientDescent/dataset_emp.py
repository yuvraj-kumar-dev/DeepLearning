import pandas as pd
import numpy as np

np.random.seed(16)

#True Weights
true_w1 = 16
true_w2 = 9
true_w3 = 8
true_bias = 7

emp_id = np.array([f'emp_{i}' for i in range(1,101)])
performance = np.random.randint(1,11,100)
experience = np.random.randint(1,11,100)
projects = experience + np.random.randint(1,5,100)
bonus = (true_w1*performance)+(true_w2*experience)+(true_w3*projects)+true_bias

df = pd.DataFrame(
    {
        'Employee_id':emp_id,
        'Performance':performance,
        'Experience':experience,
        'Projects':projects,
        'Bonus':bonus
    }
)

df.to_csv('emp_bonus.csv', index=False)



