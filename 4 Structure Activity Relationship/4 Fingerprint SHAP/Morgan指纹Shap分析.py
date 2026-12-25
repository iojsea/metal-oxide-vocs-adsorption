import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '3 Traditional ML'))
from pipeline import explain

if __name__ == '__main__':
    explain('Morgan')
