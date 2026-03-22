from ucimlrepo import fetch_ucirepo 
import pandas as pd
import numpy as np

# use gait pattern data from UC Ivrine ML library
# leg: 1 = left, 2 = right 
# joint: 1 = ankle, 2 = knee, 3 = hip 
# angle: joint angle in degrees
class MockData:
    def __init__(self):
        gait_data = fetch_ucirepo(id=760)
        self.df = pd.DataFrame(gait_data['data']['features'])

    # returns 2d array of [time(s): [left_knee_angle, left_hip_angle, right_knee_angle, right_hip_angle]]
    def get_trajectory(self, subject_id: int) -> np.ndarray:
        # get subject's left and right side of knee and hip joint angles
        subset : pd.DataFrame = self.df[
            (self.df.subject == subject_id) &
            (self.df.condition == 1) &
            (self.df.replication == 1) &
            (self.df.joint.isin([2, 3]))
        ]
        trajectory = subset.pivot(index='time', columns=['leg', 'joint'], values='angle')
        return pd.DataFrame.to_numpy(trajectory)