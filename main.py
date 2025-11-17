from args import get_args
from train import run_training

if __name__ == "__main__":
   
    args = get_args()
    
    run_training(args)