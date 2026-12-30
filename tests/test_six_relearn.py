import unittest
from src.six.relearn import scientific_fields

class Identity(unittest.TestCase):
    def test_only_ignore_environment_times(self):
        data={'utc':'yesterday','setup':1.,'trained':[{'loss':.3,'elapsed':2,'weights':'123'}]}
        later={'utc':'today','setup':7.,'trained':[{'loss':.3,'elapsed':5,'weights':'123'}]}
        self.assertEqual(scientific_fields(data),scientific_fields(later))
        for name,value in [('loss',.300001),('weights','124')]:
            edited={**later,'trained':[{**later['trained'][0],name:value}]}
            self.assertNotEqual(scientific_fields(data),scientific_fields(edited))
        self.assertEqual(data['trained'][0]['elapsed'],2)

if __name__=='__main__':unittest.main()
