import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['infer.py',
            '--model_dir', 'models',
            '--data', '../data/raw/Test.csv',
            '--train_data', '../data/raw/Train.csv',
            '--output', 'models/submission_alpha055.csv',
            '--config', 'config.yml',
            '--alpha', '0.55']
from infer import main
main()
