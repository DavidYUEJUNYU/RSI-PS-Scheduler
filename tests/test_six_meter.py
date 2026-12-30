import unittest,json
import numpy as np
from meter6 import decomposition,summarize,TASKS
from src.six.splits import REPS


class Pairing(unittest.TestCase):
    @staticmethod
    def window(w,s):
        return dict(tokens=400,main=w*s*2.5,mean_W=w,sampled_s=s,seconds=s+.1,calls=100)

    def test_shorter_window_can_consume_more(self):
        a=self.window(150,8)
        b=self.window(100,10)
        d=decomposition(a,b)
        self.assertAlmostEqual(d['saving'],-20)
        self.assertAlmostEqual(d['sensor_saving'],20)
        self.assertAlmostEqual(d['power_saving'],-50)
        a['tokens']-=1
        with self.assertRaises(AssertionError):decomposition(a,b)

    def test_preserve_the_three_scenes_of_each_repeat(self):
        rows=[]
        for r in range(REPS):
            for s,name in enumerate(TASKS):
                rows.append(dict(rep=r,scene=name,position=s+1,session=1+(r%2),saving=10.,error=0.,
                                 main_J_per_1k=90.*(s+1),ref_J_per_1k=100.*(s+1),
                                 calls_saving=10.,clock_saving=10.,sensor_saving=10.,power_saving=np.float64(-1.),
                                 power_W=60.,ref_power_W=60.,temperature=55.,ref_temperature=52.))
        z=summarize(rows)
        self.assertEqual(json.loads(json.dumps(z))['all']['faster_and_higher_watts'],3*REPS)
        self.assertEqual(z['all']['n'],REPS*3)
        self.assertEqual(z['all']['cheaper'],REPS*3)
        self.assertAlmostEqual(z['leave_min'],10)
        self.assertAlmostEqual(z['leave_max'],10)
        with self.assertRaises(AssertionError):summarize(rows[:-1]+[rows[-2]])

if __name__=='__main__':unittest.main()
